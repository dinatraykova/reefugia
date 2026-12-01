"""Multi-year DHW trends from NOAA Coral Reef Watch 5 km data."""

import os
import tempfile
import time

import pandas as pd
import requests
import xarray as xr
import zarr

from reefugia.analyse import area_weighted_mean
from reefugia.constants import ZARR_FORMAT
from reefugia.fetch import get_region


# ── Data access ──────────────────────────────────────────────────────────────

# NOAA CRW 5 km daily data on ERDDAP (used for validation); the second is a mirror
CRW_URLS = (
    "https://coastwatch.pfeg.noaa.gov/erddap/griddap/NOAA_DHW",
    "https://upwell.pfeg.noaa.gov/erddap/griddap/dhw_5km",
)

# NOAA CRW annual max DHW files (ct5km_dhw-max_v3.1_YYYY.nc, used for trends); the second is a mirror
CRW_COMPOSITE_URLS = (
    "https://www.star.nesdis.noaa.gov/pub/socd/mecb/crw/data/5km/v3.1_op/nc/v1.0/annual",
    "https://coastwatch.noaa.gov/pub/socd/mecb/crw/data/5km/v3.1_op/nc/v1.0/annual",
)

# servers that refused to connect this session
_unreachable = set()

TIMEOUT = (30, 900)  # seconds to connect, and to wait for data


def _download_nc(url: str, engine: str, read) -> xr.DataArray:
    # stream a NetCDF file to a temporary file, then load read(ds) into memory
    fd, tmp = tempfile.mkstemp(suffix=".nc")
    os.close(fd)
    try:
        with requests.get(url, stream=True, timeout=TIMEOUT) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for block in r.iter_content(chunk_size=1 << 20):
                    f.write(block)
        with xr.open_dataset(tmp, engine=engine) as ds:
            return read(ds).load()
    finally:
        os.remove(tmp)


def _download_crw(region_name: str, start: str, end: str, variable: str) -> xr.DataArray:
    # one ERDDAP request; slow servers are retried once, unreachable ones skipped
    b = get_region(region_name)
    query = (f"{variable}[({start}T12:00:00Z):1:({end}T12:00:00Z)]"
             f"[({b['max_lat']}):1:({b['min_lat']})]"  # latitude is stored north → south
             f"[({b['min_lon']}):1:({b['max_lon']})]")
    errors = []
    for url in [u for u in CRW_URLS if u not in _unreachable]:
        for attempt in (1, 2):
            try:
                return _download_nc(f"{url}.nc?{query}", "scipy", lambda ds: ds[variable])
            except requests.ConnectTimeout as e:
                _unreachable.add(url)
                errors.append(f"  {url}: {type(e).__name__}: {str(e)[:200]}")
                break
            except requests.RequestException as e:
                errors.append(f"  {url} (attempt {attempt}): {type(e).__name__}: {str(e)[:200]}")
                status = getattr(e.response, "status_code", None)
                if status is not None and status < 500:
                    break  # a bad request won't succeed on retry
                if attempt == 1:
                    time.sleep(30)
    raise ConnectionError("Could not download from any NOAA CRW server:\n" + "\n".join(errors))


def _download_range(region_name: str, start: str, end: str, variable: str) -> xr.DataArray:
    # 3-month requests, 5 s apart, as NOAA asks
    starts = pd.date_range(start, end, freq="QS").union([pd.Timestamp(start)])
    ends = list(starts[1:] - pd.Timedelta(days=1)) + [pd.Timestamp(end)]
    pieces: list[xr.DataArray] = []
    for k, (piece_start, piece_end) in enumerate(zip(starts, ends)):
        if k:
            time.sleep(5)
        pieces.append(_download_crw(region_name, piece_start.strftime("%Y-%m-%d"),
                                    piece_end.strftime("%Y-%m-%d"), variable))
    return xr.concat(pieces, dim="time")


def _data_path(name: str) -> str:
    # NOAA CRW downloads live in data/crw/ (per-year pieces in data/crw/years/)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(repo_root, "data", "crw", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def _save(da: xr.DataArray, name: str, path: str) -> None:
    da.to_dataset(name=name).to_zarr(path, zarr_format=ZARR_FORMAT, mode="w")
    zarr.consolidate_metadata(path)


def load_or_fetch_crw_daily(region_name: str, start: str, end: str,
                            variable: str = "CRW_DHW") -> xr.DataArray:
    """Cached daily NOAA CRW data for a region and date range (dates as YYYY-MM-DD),
    e.g. CRW_DHW, CRW_SST or CRW_HOTSPOT. Downloads in 3-month pieces."""
    name = variable.lower().removeprefix("crw_")
    path = _data_path(f"{name}_{region_name}_{start}_{end}.zarr")
    if os.path.exists(path):
        return xr.open_zarr(path, zarr_format=ZARR_FORMAT, consolidated=True)[variable]
    da = _download_range(region_name, start, end, variable)
    _save(da, variable, path)
    return da


def _download_composite(year: int, region_name: str) -> xr.DataArray:
    # global yearly file, cut to the region straight away
    b = get_region(region_name)

    def read(ds):
        da = ds.rename({"lat": "latitude", "lon": "longitude"})["degree_heating_week"]
        da = da.squeeze(drop=True).sortby("latitude")
        return da.sel(latitude=slice(b["min_lat"], b["max_lat"]),
                      longitude=slice(b["min_lon"], b["max_lon"]))

    errors = []
    for base in [u for u in CRW_COMPOSITE_URLS if u not in _unreachable]:
        url = f"{base}/ct5km_dhw-max_v3.1_{year}.nc"
        try:
            return _download_nc(url, "h5netcdf", read)
        except requests.ConnectTimeout as e:
            _unreachable.add(base)
            errors.append(f"{url}: {e}")
        except requests.RequestException as e:
            errors.append(f"{url}: {e}")
    raise ConnectionError("Could not download the NOAA CRW annual file:\n" + "\n".join(errors))


def load_or_fetch_crw_annual_max(region_name: str, start_year: int = 1986,
                                 end_year: int = 2025) -> xr.DataArray:
    """Cached annual max NOAA CRW DHW per pixel (dims: year, latitude, longitude), from
    NOAA's ready-made annual files. Each year is cached on its own, so an interrupted
    run resumes. Matches the maximum of the daily data (checked in nb03)."""
    path = _data_path(f"dhw_annual_max_composite_{region_name}_{start_year}_{end_year}.zarr")
    if os.path.exists(path):
        return xr.open_zarr(path, zarr_format=ZARR_FORMAT, consolidated=True)["dhw"]

    years: list[xr.DataArray] = []
    for year in range(start_year, end_year + 1):
        year_path = _data_path(f"years/dhw_annual_max_composite_{region_name}_{year}.zarr")
        if os.path.exists(year_path):
            year_max = xr.open_zarr(year_path, zarr_format=ZARR_FORMAT, consolidated=True)["dhw"]
        else:
            if years:
                time.sleep(5)
            print(f"Downloading NOAA CRW annual max DHW for {year}...")
            year_max = _download_composite(year, region_name)
            _save(year_max, "dhw", year_path)
        years.append(year_max.expand_dims(year=[year]))

    dhw = xr.concat(years, dim="year").compute()
    _save(dhw, "dhw", path)
    return dhw


# ── Trend fitting ─────────────────────────────────────────────────────────────

def fit_trend(da_annual: xr.DataArray, degree: int = 1) -> dict:
    """Polynomial fit to regional annual max DHW; returns dict incl. coefficients and r2."""
    regional_mean = area_weighted_mean(da_annual).compute()
    coefficients = regional_mean.polyfit("year", degree, skipna=True)["polyfit_coefficients"]
    y_fit = xr.polyval(regional_mean.year, coefficients).where(regional_mean.notnull())

    residual = ((regional_mean - y_fit) ** 2).sum()
    total = ((regional_mean - regional_mean.mean()) ** 2).sum()

    return {
        "degree": degree,
        "years": regional_mean.year.values.astype(float),
        "values": regional_mean.values,
        "y_fit": y_fit.values,
        "r2": float(1 - residual / total),
        "coefficients": coefficients,
    }


def pixel_trend(da_annual: xr.DataArray, degree: int = 1) -> xr.DataArray:
    """Per-pixel trend slope in DHW/yr (at the last year if degree > 1)."""
    da = da_annual.compute()
    coefficients = da.polyfit("year", degree, skipna=True)["polyfit_coefficients"]
    last_year = float(da.year[-1])
    k = coefficients.degree
    slope = (k * coefficients * last_year ** (k - 1)).sum("degree")
    return slope.where(da.notnull().sum("year") >= max(3, degree + 1))
