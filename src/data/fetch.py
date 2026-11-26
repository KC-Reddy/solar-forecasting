"""Fetch real daily solar/meteorological data from the NASA POWER API.

NASA POWER daily point API docs:
https://power.larc.nasa.gov/docs/services/api/temporal/daily/

This module is defensive by design: NASA POWER's cloud-amount parameter name
has changed across API versions/endpoints (``CLOUD_AMT`` vs ``CLD_AMT``), and
any requested parameter can silently be unavailable for a given point/date
range. We therefore probe parameter availability dynamically, drop whatever
fails, log it, and never let a single bad parameter crash the whole fetch.
"""

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.utils.config import resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


class NasaPowerFetchError(RuntimeError):
    """Raised when the NASA POWER API cannot be reached after all retries."""


def _request_with_retries(
    url: str,
    params: dict[str, Any],
    max_retries: int,
    backoff_factor: float,
    timeout: int,
) -> requests.Response:
    """GET a URL with exponential backoff retry.

    Args:
        url: Target endpoint.
        params: Query parameters.
        max_retries: Maximum number of attempts.
        backoff_factor: Multiplier for exponential backoff (seconds = factor ** attempt).
        timeout: Per-request timeout in seconds.

    Returns:
        The successful ``requests.Response``.

    Raises:
        NasaPowerFetchError: If all retry attempts fail.
    """
    last_exception: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            if response.status_code == 200:
                return response
            # 4xx/5xx: log and treat as retryable unless it's the final attempt.
            logger.warning(
                "NASA POWER request failed (attempt %d/%d): HTTP %d — %s",
                attempt, max_retries, response.status_code, response.text[:300],
            )
            last_exception = NasaPowerFetchError(
                f"HTTP {response.status_code}: {response.text[:300]}"
            )
        except requests.RequestException as exc:
            logger.warning(
                "NASA POWER request raised an exception (attempt %d/%d): %s",
                attempt, max_retries, exc,
            )
            last_exception = exc

        if attempt < max_retries:
            sleep_time = backoff_factor ** attempt
            logger.info("Retrying in %.1fs...", sleep_time)
            time.sleep(sleep_time)

    raise NasaPowerFetchError(
        f"Failed to fetch data from NASA POWER after {max_retries} attempts"
    ) from last_exception


def _probe_cloud_parameter(
    base_url: str,
    base_params: dict[str, Any],
    candidates: list[str],
    timeout: int,
) -> str | None:
    """Determine which cloud-amount parameter name the API accepts.

    Sends a lightweight single-day request for each candidate parameter name
    and returns the first one that comes back with real (non-fill) data.

    Args:
        base_url: NASA POWER API base URL.
        base_params: Shared query params (community, lat/lon/dates/format).
        candidates: Candidate parameter names to try, in priority order.
        timeout: Per-request timeout in seconds.

    Returns:
        The working parameter name, or None if none of the candidates work.
    """
    probe_params = dict(base_params)
    # Cheap 2-day probe window instead of the full multi-year range.
    probe_params["start"] = base_params["start"]
    probe_params["end"] = base_params["start"]

    for candidate in candidates:
        probe_params["parameters"] = candidate
        try:
            response = requests.get(base_url, params=probe_params, timeout=timeout)
            if response.status_code != 200:
                logger.warning(
                    "Cloud parameter probe '%s' failed: HTTP %d",
                    candidate, response.status_code,
                )
                continue
            payload = response.json()
            param_data = (
                payload.get("properties", {}).get("parameter", {}).get(candidate)
            )
            if param_data:
                logger.info("Cloud parameter resolved to '%s'", candidate)
                return candidate
            logger.warning(
                "Cloud parameter probe '%s' returned HTTP 200 but no data field", candidate
            )
        except (requests.RequestException, ValueError) as exc:
            logger.warning("Cloud parameter probe '%s' raised: %s", candidate, exc)

    logger.warning(
        "None of the cloud parameter candidates %s were available — "
        "proceeding without a cloud-amount feature.",
        candidates,
    )
    return None


def fetch_nasa_power_data(config: dict[str, Any]) -> pd.DataFrame:
    """Fetch daily NASA POWER data for the configured location/date range.

    Handles: parameter-name variability (cloud amount), retries with
    exponential backoff, raw JSON caching, and -999 fill-value replacement
    with NaN.

    Args:
        config: Full pipeline configuration (as loaded from config.yaml).

    Returns:
        DataFrame indexed by date with one column per successfully retrieved
        parameter.
    """
    data_cfg = config["data"]
    location_cfg = config["location"]

    base_params = {
        "latitude": location_cfg["latitude"],
        "longitude": location_cfg["longitude"],
        "community": data_cfg["community"],
        "format": "JSON",
        "start": data_cfg["start_date"],
        "end": data_cfg["end_date"],
    }

    core_parameters = list(data_cfg["parameters"])
    cloud_candidates = list(data_cfg.get("cloud_parameter_candidates", []))
    timeout = data_cfg["request_timeout_seconds"]

    resolved_cloud_param = None
    if cloud_candidates:
        resolved_cloud_param = _probe_cloud_parameter(
            data_cfg["base_url"], base_params, cloud_candidates, timeout
        )

    requested_parameters = list(core_parameters)
    if resolved_cloud_param:
        requested_parameters.append(resolved_cloud_param)

    query_params = dict(base_params)
    query_params["parameters"] = ",".join(requested_parameters)

    logger.info(
        "Requesting NASA POWER data for %s (%s, %s) from %s to %s: %s",
        location_cfg["name"], location_cfg["latitude"], location_cfg["longitude"],
        data_cfg["start_date"], data_cfg["end_date"], requested_parameters,
    )

    response = _request_with_retries(
        data_cfg["base_url"],
        query_params,
        max_retries=data_cfg["max_retries"],
        backoff_factor=data_cfg["backoff_factor"],
        timeout=timeout,
    )
    payload = response.json()

    # If some parameters silently failed even though the request succeeded,
    # drop them gracefully rather than crashing downstream.
    param_block = payload.get("properties", {}).get("parameter", {})
    missing_params = [p for p in requested_parameters if p not in param_block]
    if missing_params:
        logger.warning(
            "Requested parameters not present in API response, dropping: %s",
            missing_params,
        )

    raw_cache_path = resolve_path(data_cfg["raw_cache_path"])
    raw_cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(raw_cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    logger.info("Cached raw NASA POWER response to %s", raw_cache_path)

    df = _parse_power_payload(payload, fill_value=data_cfg["fill_value"])

    processed_path = resolve_path(data_cfg["processed_csv_path"])
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_path, index_label="date")
    logger.info("Saved processed CSV to %s (%d rows, %d columns)", processed_path, *df.shape)

    return df


def _parse_power_payload(payload: dict[str, Any], fill_value: int) -> pd.DataFrame:
    """Convert the raw NASA POWER JSON payload into a tidy DataFrame.

    Args:
        payload: Raw JSON response from the NASA POWER API.
        fill_value: NASA's missing-data sentinel (typically -999) to convert
            to NaN.

    Returns:
        DataFrame indexed by date (datetime64), one column per parameter.
    """
    param_block = payload.get("properties", {}).get("parameter", {})
    if not param_block:
        raise NasaPowerFetchError("NASA POWER response contained no parameter data")

    series = {}
    for param_name, date_values in param_block.items():
        s = pd.Series(date_values, name=param_name)
        s.index = pd.to_datetime(s.index, format="%Y%m%d")
        series[param_name] = s

    df = pd.DataFrame(series)
    df.sort_index(inplace=True)
    df.index.name = "date"

    n_fill = (df == fill_value).sum().sum()
    if n_fill > 0:
        logger.warning("Replacing %d fill-value (%s) entries with NaN", n_fill, fill_value)
    df = df.replace(fill_value, pd.NA).astype(float)

    return df


def _cache_matches_config(df: pd.DataFrame, config: dict[str, Any]) -> bool:
    """Check that a cached processed CSV still matches the configured request.

    v1: without this check, changing ``data.start_date``, ``data.end_date`` or
    ``data.parameters`` in config.yaml would silently keep using an old cached
    CSV (for example the v0 2023-2024 file).

    Args:
        df: Cached processed data frame.
        config: Full pipeline configuration.

    Returns:
        True if the cache covers the configured dates and parameters.
    """
    data_cfg = config["data"]
    wanted_start = pd.Timestamp(data_cfg["start_date"])
    wanted_end = pd.Timestamp(data_cfg["end_date"])
    missing_columns = [p for p in data_cfg["parameters"] if p not in df.columns]
    if missing_columns:
        logger.info("Cache is missing configured parameters %s", missing_columns)
        return False
    if df.index.min() != wanted_start or df.index.max() != wanted_end:
        logger.info(
            "Cache covers %s to %s but config asks for %s to %s",
            df.index.min().date(), df.index.max().date(), wanted_start.date(), wanted_end.date(),
        )
        return False
    return True


def load_or_fetch(config: dict[str, Any], force_refetch: bool = False) -> pd.DataFrame:
    """Load cached processed data if present and current, else fetch fresh.

    Args:
        config: Full pipeline configuration.
        force_refetch: If True, always hit the live API even if a cached
            processed CSV exists.

    Returns:
        DataFrame of daily NASA POWER data.
    """
    processed_path = resolve_path(config["data"]["processed_csv_path"])
    if processed_path.exists() and not force_refetch:
        logger.info("Loading cached processed data from %s", processed_path)
        df = pd.read_csv(processed_path, index_col="date", parse_dates=True)
        if _cache_matches_config(df, config):
            return df
        logger.info("Cached data does not match config.yaml; fetching fresh data")

    return fetch_nasa_power_data(config)
