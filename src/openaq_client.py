from __future__ import annotations

import gzip
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .config import (
    DEFAULT_LOCATION_LABEL,
    OPENAQ_ARCHIVE_BASE_URL,
    OPENAQ_BASE_URL,
    RAW_DIR,
    get_api_key,
)


@dataclass(frozen=True)
class ArchiveDownloadResult:
    dataframe: pd.DataFrame
    downloaded_files: int
    missing_files: int


class OpenAQClient:
    def __init__(self, api_key: str | None = None, base_url: str = OPENAQ_BASE_URL):
        self.api_key = api_key or get_api_key()
        if not self.api_key:
            raise ValueError("OPENAQ_API_KEY is required for OpenAQ API v3 requests.")

        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update({"X-API-Key": self.api_key})

    def close(self) -> None:
        self.session.close()

    def _get(self, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        response = self.session.get(url, params=params, timeout=45)
        response.raise_for_status()
        return response.json()

    def paginated_get(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        limit: int = 1000,
        max_pages: int | None = None,
    ) -> list[dict[str, Any]]:
        params = dict(params or {})
        params["limit"] = limit
        page = 1
        rows: list[dict[str, Any]] = []

        while True:
            params["page"] = page
            payload = self._get(endpoint, params=params)
            results = payload.get("results", [])
            rows.extend(results)

            found = payload.get("meta", {}).get("found")
            if not results:
                break
            if isinstance(found, int) and page * limit >= found:
                break
            if max_pages is not None and page >= max_pages:
                break
            page += 1

        return rows

    def list_locations(
        self,
        coordinates: str,
        radius: int = 25_000,
        iso: str = "IT",
        parameters_id: int | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "coordinates": coordinates,
            "radius": radius,
            "iso": iso,
        }
        if parameters_id is not None:
            params["parameters_id"] = parameters_id
        return self.paginated_get("/locations", params=params, limit=limit)

    def list_location_sensors(self, location_id: int) -> list[dict[str, Any]]:
        return self.paginated_get(f"/locations/{location_id}/sensors", limit=1000)

    def sensor_hours(
        self,
        sensor_id: int,
        datetime_from: str,
        datetime_to: str,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        params = {"datetime_from": datetime_from, "datetime_to": datetime_to}
        return self.paginated_get(f"/sensors/{sensor_id}/hours", params=params, limit=limit)


def archive_url(location_id: int, day: date) -> str:
    return (
        f"{OPENAQ_ARCHIVE_BASE_URL}/records/csv.gz/"
        f"locationid={location_id}/year={day:%Y}/month={day:%m}/"
        f"location-{location_id}-{day:%Y%m%d}.csv.gz"
    )


def iter_days(start: str | date, end: str | date) -> list[date]:
    if isinstance(start, str):
        start_date = datetime.fromisoformat(start).date()
    else:
        start_date = start

    if isinstance(end, str):
        end_date = datetime.fromisoformat(end).date()
    else:
        end_date = end

    days = []
    current = start_date
    while current <= end_date:
        days.append(current)
        current += timedelta(days=1)
    return days


def _download_archive_day(location_id: int, day: date) -> pd.DataFrame | None:
    url = archive_url(location_id, day)
    response = requests.get(url, timeout=45)
    if response.status_code == 404:
        return None
    response.raise_for_status()

    with gzip.GzipFile(fileobj=io.BytesIO(response.content)) as gz:
        frame = pd.read_csv(gz)

    frame["source"] = "OpenAQ AWS archive"
    frame["source_url"] = url
    frame["station_name"] = DEFAULT_LOCATION_LABEL
    frame["archive_file_date"] = day.isoformat()
    return frame


def download_archive_range(
    location_id: int,
    start_date: str,
    end_date: str,
    output_path: Path | None = None,
    max_workers: int = 10,
) -> ArchiveDownloadResult:
    days = iter_days(start_date, end_date)
    frames: list[pd.DataFrame] = []
    missing_files = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_download_archive_day, location_id, day): day
            for day in days
        }

        for future in as_completed(futures):
            day = futures[future]
            try:
                frame = future.result()
            except requests.HTTPError as exc:
                if exc.response is not None and exc.response.status_code == 404:
                    missing_files += 1
                    continue
                raise RuntimeError(f"Archive download failed for {day}") from exc

            if frame is None or frame.empty:
                missing_files += 1
                continue
            frames.append(frame)

    if not frames:
        raise RuntimeError("No archive files were downloaded.")

    data = pd.concat(frames, ignore_index=True).sort_values(["datetime", "parameter"])
    output_path = output_path or RAW_DIR / (
        f"openaq_torino_rubino_{start_date}_{end_date}_raw.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)

    return ArchiveDownloadResult(
        dataframe=data,
        downloaded_files=len(frames),
        missing_files=missing_files,
    )


def flatten_hourly_api_response(
    rows: list[dict[str, Any]],
    location_id: int,
    station_name: str = DEFAULT_LOCATION_LABEL,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for row in rows:
        period = row.get("period") or {}
        parameter = row.get("parameter") or {}
        coordinates = row.get("coordinates") or {}
        datetime_from = period.get("datetimeFrom") or {}

        records.append(
            {
                "location_id": location_id,
                "sensors_id": row.get("sensorId") or row.get("sensorsId"),
                "location": station_name,
                "datetime": datetime_from.get("local") or datetime_from.get("utc"),
                "lat": coordinates.get("latitude"),
                "lon": coordinates.get("longitude"),
                "parameter": parameter.get("name"),
                "units": parameter.get("units"),
                "value": row.get("value"),
                "source": "OpenAQ API v3",
                "station_name": station_name,
            }
        )
    return pd.DataFrame.from_records(records)
