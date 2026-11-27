import xarray as xr
import numpy as np
import calendar
import pandas as pd
import warnings
warnings.filterwarnings("ignore", message="All-NaN slice encountered")

from reefugia.constants import KELVIN_TO_CELSIUS

# robust extremes: the top 1% of ocean pixels, so a few bad coastal pixels can't set them
TOP_QUANTILE = 0.99


def hotspot(field: xr.DataArray, q: float = TOP_QUANTILE) -> tuple[float, float]:
    """(lat, lon) of the hottest area: the top-1% pixel nearest the centre of all
    top-1% pixels, so one outlier pixel can't move it."""
    threshold = float(field.quantile(q))
    top = field.where(field >= threshold).stack(pixel=("latitude", "longitude")).dropna("pixel")
    lat, lon = top.latitude.values, top.longitude.values
    nearest = np.argmin((lat - lat.mean()) ** 2 + (lon - lon.mean()) ** 2)
    return float(lat[nearest]), float(lon[nearest])


def area_weighted_mean(da: xr.DataArray) -> xr.DataArray:
    return _weighted(da).mean(dim=["latitude", "longitude"])


def _weighted(field: xr.DataArray):
    # pixels shrink towards the poles, so weight each by cos(latitude)
    return field.weighted(np.cos(np.deg2rad(field.latitude)))


def summarise_mhw(mhw_days: xr.DataArray, ocean_mask: xr.DataArray) -> dict:
    """Ocean-only, area-weighted summary stats of MHW days per pixel."""

    days = mhw_days.where(ocean_mask)
    hotspot_lat, hotspot_lon = hotspot(days)
    w = _weighted(days)

    return {
    "n_ocean_pixels": int(days.count()),
    "mean_days": float(w.mean()),
    "median_days": float(w.quantile(0.5)),
    "p99_days": float(w.quantile(TOP_QUANTILE)),
    "max_days": float(days.max()),
    "pct_affected": float(_weighted((days > 0).where(days.notnull())).mean() * 100),
    "hotspot_lat": hotspot_lat,
    "hotspot_lon": hotspot_lon,
    }

def summarise_dhw(dhw: xr.DataArray, ocean_mask: xr.DataArray) -> dict:
    """Ocean-only, area-weighted summary stats of peak DHW per pixel."""

    peak = dhw.max(dim='time').where(ocean_mask)
    hotspot_lat, hotspot_lon = hotspot(peak)
    w = _weighted(peak)
    ocean = peak.notnull()

    return{
        "n_ocean_pixels": int(peak.count()),
        "p99_dhw": float(w.quantile(TOP_QUANTILE)),
        "max_dhw": float(peak.max()),
        "mean_peak_dhw": float(w.mean()),
        "pct_above_4": float(_weighted((peak >= 4).where(ocean)).mean() * 100),
        "pct_above_8": float(_weighted((peak >= 8).where(ocean)).mean() * 100),
        "hotspot_lat": hotspot_lat,
        "hotspot_lon": hotspot_lon,
        }

def monthly_sst_anomaly(sst: xr.DataArray, monthly_climatology: xr.DataArray, ocean_mask: xr.DataArray) -> pd.DataFrame:
    """Monthly regional mean SST vs the 1991–2020 climatology (°C)."""

    sst_monthly = (area_weighted_mean(sst.where(ocean_mask))
                     .groupby("time.month")
                     .mean()
                     .compute())

    hist_monthly = area_weighted_mean(monthly_climatology.where(ocean_mask)).compute()

    months_present = sst_monthly.month.values
    df = pd.DataFrame({
        "sst_mean": sst_monthly.values + KELVIN_TO_CELSIUS,
        "climatology_mean": hist_monthly.sel(month=months_present).values + KELVIN_TO_CELSIUS,
    }, index=[calendar.month_name[m] for m in months_present])
    df.index.name = "month"
    df["anomaly"] = df["sst_mean"] - df["climatology_mean"]

    return df
