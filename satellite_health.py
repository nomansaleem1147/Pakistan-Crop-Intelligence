"""Copernicus Sentinel-2 L2A crop-health processing for Pakistan Crop Intelligence V2."""
from __future__ import annotations

from datetime import date, timedelta
from io import BytesIO
from pathlib import Path
import calendar
import math

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.mask import mask
from rasterio.io import MemoryFile
from rasterio.warp import transform_bounds
from shapely.geometry import mapping

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/process/v1"
EVALSCRIPT = r'''//VERSION=3
function setup() {
  return {
    // Use one input datasource for this single Sentinel-2 L2A collection.
    // Optical bands use their default REFLECTANCE units; SCL and dataMask
    // are categorical/DN bands and retain their documented DN values.
    input: [
      {bands: ["B02", "B04", "B08", "SCL", "dataMask"]}
    ],
    output: {bands: 3, sampleType: "FLOAT32"}
  };
}
function evaluatePixel(s) {
  // Exclude no-data, cloud shadow, medium/high cloud, cirrus and snow.
  let bad = (s.dataMask === 0 || s.SCL === 0 || s.SCL === 3 ||
             s.SCL === 8 || s.SCL === 9 || s.SCL === 10 || s.SCL === 11);
  if (bad) return [0, 0, 0];
  let ndviDen = s.B08 + s.B04;
  let eviDen = s.B08 + 6.0 * s.B04 - 7.5 * s.B02 + 1.0;
  let ndvi = Math.abs(ndviDen) > 0.000001 ? (s.B08 - s.B04) / ndviDen : 0;
  let evi = Math.abs(eviDen) > 0.000001 ? 2.5 * (s.B08 - s.B04) / eviDen : 0;
  return [ndvi, evi, 1];
}
'''


def _get_token(client_id: str, client_secret: str) -> str:
    response = requests.post(
        TOKEN_URL,
        data={"grant_type": "client_credentials", "client_id": client_id,
               "client_secret": client_secret},
        timeout=45,
    )
    if response.status_code != 200:
        raise RuntimeError(f"Copernicus authentication failed ({response.status_code}). Check the OAuth client credentials in Streamlit Secrets.")
    token = response.json().get("access_token")
    if not token:
        raise RuntimeError("Copernicus authentication response did not contain an access token.")
    return token


def _month_interval(year: int, month: int):
    start = date(year, month, 1)
    last_day = calendar.monthrange(year, month)[1]
    end = date(year, month, last_day)
    # Use an exclusive next-day boundary for the API time interval.
    return start.isoformat() + "T00:00:00Z", end.isoformat() + "T23:59:59Z"


def _request_month(token: str, bbox, epsg: int, resolution: float,
                   year: int, month: int, max_cloud: int):
    start, end = _month_interval(year, month)
    payload = {
        "input": {
            "bounds": {
                "bbox": [float(v) for v in bbox],
                "properties": {"crs": f"http://www.opengis.net/def/crs/EPSG/0/{epsg}"},
            },
            "data": [{
                "type": "sentinel-2-l2a",
                "dataFilter": {
                    "timeRange": {"from": start, "to": end},
                    "maxCloudCoverage": int(max_cloud),
                    "mosaickingOrder": "leastCC",
                },
            }],
        },
        "output": {
            "resx": float(resolution), "resy": float(resolution),
            "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}],
        },
        "evalscript": EVALSCRIPT,
    }
    response = requests.post(
        PROCESS_URL,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        json=payload,
        timeout=(30, 240),
    )
    if response.status_code == 404 or (response.status_code == 400 and "no data" in response.text.lower()):
        return None
    if response.status_code != 200:
        detail = response.text[:700].replace("\n", " ")
        raise RuntimeError(f"Sentinel Hub request failed for {year}-{month:02d} ({response.status_code}): {detail}")
    try:
        with MemoryFile(response.content) as memfile:
            with memfile.open() as src:
                arr = src.read()
                profile = src.profile.copy()
    except Exception as exc:
        raise RuntimeError(f"Could not read Copernicus GeoTIFF for {year}-{month:02d}: {exc}") from exc
    if arr.ndim != 3 or arr.shape[0] < 3:
        raise RuntimeError("Copernicus response did not contain the expected NDVI, EVI and valid-data bands.")
    return arr[:3].astype("float32"), profile


def run_annual_health_analysis(aoi_wgs84, year: int, max_cloud: int,
                               client_id: str, client_secret: str,
                               output_dir: str | Path):
    """Build monthly Sentinel-2 L2A NDVI/EVI composites and annual AOI products."""
    if not client_id or not client_secret:
        raise ValueError("Copernicus OAuth client credentials are not configured in Streamlit Secrets.")

    aoi_gdf = gpd.GeoDataFrame({"id": [1]}, geometry=[aoi_wgs84], crs="EPSG:4326")
    metric_crs = aoi_gdf.estimate_utm_crs()
    if metric_crs is None:
        raise ValueError("Could not determine a suitable projected CRS for this AOI.")
    aoi_metric = aoi_gdf.to_crs(metric_crs).geometry.iloc[0]
    epsg = metric_crs.to_epsg()
    if epsg is None:
        raise ValueError("Could not determine EPSG code for the AOI projection.")

    minx, miny, maxx, maxy = aoi_metric.bounds
    width_m, height_m = maxx - minx, maxy - miny
    if width_m <= 0 or height_m <= 0:
        raise ValueError("AOI has zero width or height.")
    # Bound public-app processing costs. Preserve 10 m where possible, coarsen only for larger extents.
    resolution = max(10.0, width_m / 900.0, height_m / 900.0)
    pixel_width = math.ceil(width_m / resolution)
    pixel_height = math.ceil(height_m / resolution)
    if pixel_width * pixel_height > 810_000:
        raise ValueError("AOI is too large for this public-app processing limit. Please upload a smaller AOI (maximum approximately 810,000 output pixels).")

    token = _get_token(client_id, client_secret)
    monthly_arrays = []
    monthly_profiles = []
    monthly_rows = []
    successful_months = []

    for month in range(1, 13):
        result = _request_month(token, (minx, miny, maxx, maxy), epsg,
                                resolution, year, month, max_cloud)
        if result is None:
            monthly_rows.append({"month": calendar.month_abbr[month], "month_number": month,
                                 "mean_ndvi": np.nan, "mean_evi": np.nan,
                                 "valid_area_ha": 0.0, "valid_pixels": 0})
            continue
        arr, profile = result
        # Clip every monthly image to the exact user AOI, not just its rectangular bbox.
        with MemoryFile() as memfile:
            with memfile.open(**profile) as dst:
                dst.write(arr)
            with memfile.open() as src:
                clipped, clipped_transform = mask(src, [mapping(aoi_metric)], crop=True, filled=True, nodata=0)
                clipped_profile = src.profile.copy()
                clipped_profile.update(height=clipped.shape[1], width=clipped.shape[2], transform=clipped_transform)
        ndvi, evi, valid = clipped[0], clipped[1], clipped[2] > 0.5
        valid &= np.isfinite(ndvi) & np.isfinite(evi)
        if valid.any():
            pixel_area_ha = (abs(clipped_transform.a * clipped_transform.e) / 10000.0)
            monthly_rows.append({
                "month": calendar.month_abbr[month], "month_number": month,
                "mean_ndvi": float(np.mean(ndvi[valid])),
                "mean_evi": float(np.mean(evi[valid])),
                "valid_area_ha": float(valid.sum() * pixel_area_ha),
                "valid_pixels": int(valid.sum()),
            })
            monthly_arrays.append((ndvi, evi, valid))
            monthly_profiles.append(clipped_profile)
            successful_months.append(month)
        else:
            monthly_rows.append({"month": calendar.month_abbr[month], "month_number": month,
                                 "mean_ndvi": np.nan, "mean_evi": np.nan,
                                 "valid_area_ha": 0.0, "valid_pixels": 0})

    if not monthly_arrays:
        raise RuntimeError(f"No usable Sentinel-2 observations found in {year} for this AOI with cloud cover ≤ {max_cloud}%. Try another year, a higher cloud threshold, or a different AOI.")

    # Monthly arrays may have different clipped extents. Warp them onto the first month's grid.
    from rasterio.warp import reproject, Resampling
    ref = monthly_profiles[0]
    h, w = ref["height"], ref["width"]
    ndvi_stack, evi_stack = [], []
    for ndvi, evi, valid in monthly_arrays:
        src_profile = monthly_profiles[len(ndvi_stack)]
        dst_ndvi = np.full((h, w), np.nan, dtype="float32")
        dst_evi = np.full((h, w), np.nan, dtype="float32")
        src_ndvi = np.where(valid, ndvi, np.nan).astype("float32")
        src_evi = np.where(valid, evi, np.nan).astype("float32")
        reproject(src_ndvi, dst_ndvi, src_transform=src_profile["transform"], src_crs=src_profile["crs"],
                  dst_transform=ref["transform"], dst_crs=ref["crs"], resampling=Resampling.nearest,
                  src_nodata=np.nan, dst_nodata=np.nan)
        reproject(src_evi, dst_evi, src_transform=src_profile["transform"], src_crs=src_profile["crs"],
                  dst_transform=ref["transform"], dst_crs=ref["crs"], resampling=Resampling.nearest,
                  src_nodata=np.nan, dst_nodata=np.nan)
        ndvi_stack.append(dst_ndvi)
        evi_stack.append(dst_evi)

    annual_ndvi = np.nanmedian(np.stack(ndvi_stack), axis=0).astype("float32")
    annual_evi = np.nanmedian(np.stack(evi_stack), axis=0).astype("float32")
    annual_valid = np.isfinite(annual_ndvi) & np.isfinite(annual_evi)

    # Crop-health classes are indicative NDVI ranges, not crop-specific calibrated thresholds.
    health = np.zeros((h, w), dtype="uint8")
    health[annual_valid & (annual_ndvi < 0.20)] = 1
    health[annual_valid & (annual_ndvi >= 0.20) & (annual_ndvi < 0.40)] = 2
    health[annual_valid & (annual_ndvi >= 0.40) & (annual_ndvi < 0.60)] = 3
    health[annual_valid & (annual_ndvi >= 0.60)] = 4

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    profile = ref.copy()
    profile.update(driver="GTiff", count=1, dtype="float32", nodata=-9999.0, compress="deflate")
    ndvi_path = out_dir / f"sentinel2_ndvi_median_{year}.tif"
    evi_path = out_dir / f"sentinel2_evi_median_{year}.tif"
    health_path = out_dir / f"sentinel2_crop_health_{year}.tif"
    for path, data in [(ndvi_path, annual_ndvi), (evi_path, annual_evi)]:
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(np.where(np.isfinite(data), data, -9999.0).astype("float32"), 1)
    health_profile = profile.copy()
    health_profile.update(dtype="uint8", nodata=0)
    with rasterio.open(health_path, "w", **health_profile) as dst:
        dst.write(health, 1)

    monthly = pd.DataFrame(monthly_rows)
    monthly_path = out_dir / f"sentinel2_monthly_ndvi_evi_{year}.csv"
    monthly.to_csv(monthly_path, index=False, encoding="utf-8-sig")

    pixel_area_ha = abs(ref["transform"].a * ref["transform"].e) / 10000.0
    health_names = {1: "Low vegetation", 2: "Moderate vegetation", 3: "Good vegetation", 4: "High vegetation"}
    health_rows = []
    for code, label in health_names.items():
        count = int(np.count_nonzero(health == code))
        health_rows.append({"health_class": label, "area_ha": count * pixel_area_ha,
                            "area_percent": (count / int(annual_valid.sum()) * 100) if annual_valid.any() else 0.0,
                            "pixels": count})
    health_stats = pd.DataFrame(health_rows)
    stats_path = out_dir / f"sentinel2_crop_health_area_{year}.csv"
    health_stats.to_csv(stats_path, index=False, encoding="utf-8-sig")

    return {
        "year": year, "monthly": monthly, "health_stats": health_stats,
        "ndvi_path": ndvi_path, "evi_path": evi_path, "health_path": health_path,
        "monthly_path": monthly_path, "stats_path": stats_path,
        "ndvi": annual_ndvi, "evi": annual_evi, "health": health,
        "valid_mask": annual_valid, "profile": ref,
        "successful_months": successful_months, "resolution_m": resolution,
        "valid_area_ha": float(annual_valid.sum() * pixel_area_ha),
        "mean_ndvi": float(np.nanmean(annual_ndvi)),
        "mean_evi": float(np.nanmean(annual_evi)),
        "health_names": health_names,
    }
