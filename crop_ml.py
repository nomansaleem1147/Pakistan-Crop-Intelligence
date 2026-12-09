"""AOI-specific Sentinel-2 crop classification using the 2022-2023 survey labels.

Training is intentionally limited to survey year 2023 because that is the labelled
reference year supplied with this project. Results are exploratory and require
spatially independent validation before operational use.
"""
from __future__ import annotations
from datetime import date
from io import BytesIO
from pathlib import Path
import json
import math
import calendar

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.io import MemoryFile
from rasterio.mask import mask
from rasterio.warp import transform_bounds, reproject, Resampling
from shapely.geometry import mapping
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
PROCESS_URL = "https://sh.dataspace.copernicus.eu/process/v1"
BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
PERIODS = [(1,3,"Q1"),(4,6,"Q2"),(7,9,"Q3"),(10,12,"Q4")]
EVALSCRIPT = r'''//VERSION=3
function setup() {
  return { input: [{bands:["B02","B03","B04","B08","B11","B12","SCL","dataMask"]}],
           output: {bands:7, sampleType:"FLOAT32"} };
}
function evaluatePixel(s) {
  let bad = (s.dataMask===0 || s.SCL===0 || s.SCL===1 || s.SCL===3 ||
             s.SCL===8 || s.SCL===9 || s.SCL===10 || s.SCL===11);
  if (bad) return [0,0,0,0,0,0,0];
  return [s.B02,s.B03,s.B04,s.B08,s.B11,s.B12,1];
}
'''

def _token(client_id, client_secret):
    r=requests.post(TOKEN_URL,data={"grant_type":"client_credentials","client_id":client_id,"client_secret":client_secret},timeout=45)
    if r.status_code != 200:
        raise RuntimeError(f"Copernicus authentication failed ({r.status_code}). Check Streamlit Secrets.")
    return r.json()["access_token"]

def _period_raster(token,bbox,epsg,resolution,year,start_month,end_month,max_cloud):
    start=f"{year}-{start_month:02d}-01T00:00:00Z"
    last=calendar.monthrange(year,end_month)[1]
    end=f"{year}-{end_month:02d}-{last:02d}T23:59:59Z"
    payload={"input":{"bounds":{"bbox":[float(v) for v in bbox],"properties":{"crs":f"http://www.opengis.net/def/crs/EPSG/0/{epsg}"}},
      "data":[{"type":"sentinel-2-l2a","dataFilter":{"timeRange":{"from":start,"to":end},"maxCloudCoverage":int(max_cloud),"mosaickingOrder":"leastCC"}}]},
      "output":{"resx":float(resolution),"resy":float(resolution),"responses":[{"identifier":"default","format":{"type":"image/tiff"}}]},"evalscript":EVALSCRIPT}
    r=requests.post(PROCESS_URL,headers={"Authorization":f"Bearer {token}","Content-Type":"application/json"},json=payload,timeout=(30,240))
    if r.status_code in (404,204) or (r.status_code==400 and "no data" in r.text.lower()): return None
    if r.status_code!=200: raise RuntimeError(f"Sentinel-2 crop-classification request failed for {year} {start_month}-{end_month} ({r.status_code}): {r.text[:500]}")
    with MemoryFile(r.content) as mf:
        with mf.open() as ds:
            return ds.read().astype("float32"), ds.profile.copy()

def _build_feature_stack(aoi,year,max_cloud,client_id,client_secret):
    aoi_gdf=gpd.GeoDataFrame(geometry=[aoi],crs="EPSG:4326")
    metric=aoi_gdf.estimate_utm_crs()
    if metric is None: raise ValueError("Could not determine projected CRS for AOI.")
    aoi_m=aoi_gdf.to_crs(metric).geometry.iloc[0]
    epsg=metric.to_epsg()
    if epsg is None: raise ValueError("AOI projection has no EPSG code.")
    minx,miny,maxx,maxy=aoi_m.bounds
    width,height=maxx-minx,maxy-miny
    resolution=max(20.0,width/900.0,height/900.0)
    if math.ceil(width/resolution)*math.ceil(height/resolution)>810000:
        raise ValueError("AOI exceeds the 810,000-pixel public processing limit. Use a smaller AOI.")
    token=_token(client_id,client_secret)
    arrays=[]; profiles=[]; period_names=[]
    for m1,m2,name in PERIODS:
        got=_period_raster(token,(minx,miny,maxx,maxy),epsg,resolution,year,m1,m2,max_cloud)
        if got is None: continue
        arr,prof=got
        with MemoryFile() as mem:
            with mem.open(**prof) as dst: dst.write(arr)
            with mem.open() as src:
                clipped,trans=mask(src,[mapping(aoi_m)],crop=True,filled=True,nodata=0)
                p=src.profile.copy();p.update(height=clipped.shape[1],width=clipped.shape[2],transform=trans)
        arrays.append(clipped);profiles.append(p);period_names.append(name)
    if len(arrays)<2:
        raise RuntimeError("Fewer than two seasonal Sentinel-2 composites were available. Increase cloud threshold, choose another year, or use an AOI with better coverage.")
    ref=profiles[0]; h,w=ref["height"],ref["width"]
    stack=[]; valid_any=np.zeros((h,w),dtype=bool)
    for arr,p in zip(arrays,profiles):
        aligned=np.full((7,h,w),np.nan,dtype="float32")
        for b in range(7):
            src=np.where(arr[b]>0,arr[b],np.nan).astype("float32") if b<6 else arr[b].astype("float32")
            reproject(src,aligned[b],src_transform=p["transform"],src_crs=p["crs"],dst_transform=ref["transform"],dst_crs=ref["crs"],resampling=Resampling.bilinear if b<6 else Resampling.nearest,src_nodata=np.nan if b<6 else 0,dst_nodata=np.nan)
        valid=aligned[6]>0.5
        valid_any |= valid
        aligned[:6,:, :] = np.where(valid[None,:,:],aligned[:6,:,:],np.nan)
        stack.extend([aligned[b] for b in range(6)])
    features=np.stack(stack,axis=0)
    # Enforce exact AOI mask on the common grid.
    with MemoryFile() as mem:
        prof=ref.copy();prof.update(count=1,dtype="uint8",nodata=0)
        with mem.open(**prof) as ds: ds.write(np.ones((h,w),dtype="uint8"),1)
        with mem.open() as ds: aoi_mask,_=mask(ds,[mapping(aoi_m)],crop=False,filled=True,nodata=0)
    valid_any &= aoi_mask[0]>0
    features[:,~valid_any]=np.nan
    names=[f"{p}_{b}" for p in period_names for b in BANDS]
    return features,valid_any,ref,names,period_names,resolution

def _fit_one_season(season, features, valid_mask, profile, feature_names, period_names,
                    resolution, gt, output_dir, year):
    season_mask = gt["Season_clean"].astype(str).str.strip().str.casefold().eq(season.casefold())
    season_gt = gt.loc[season_mask].copy()
    if len(season_gt) < 100:
        raise ValueError(f"{season}: only {len(season_gt)} crop observations fall inside this AOI; at least 100 are required.")

    coords = [(geom.x, geom.y) for geom in season_gt.geometry]
    rows = []
    for band in features:
        with rasterio.io.MemoryFile() as mem:
            p = profile.copy()
            p.update(count=1, dtype="float32", nodata=np.nan)
            with mem.open(**p) as ds:
                ds.write(band.astype("float32"), 1)
            with mem.open() as ds:
                rows.append(np.array([v[0] for v in ds.sample(coords)], dtype="float32"))
    X = np.vstack(rows).T
    y = season_gt["Description_clean"].astype(str).str.strip().values
    district_col = "District_clean" if "District_clean" in season_gt.columns else "District"
    groups = season_gt[district_col].fillna("Unknown").astype(str).values

    # Remove samples with no usable satellite feature at the survey location.
    sample_ok = np.isfinite(X).any(axis=1)
    X, y, groups = X[sample_ok], y[sample_ok], groups[sample_ok]
    season_gt = season_gt.loc[sample_ok].copy()
    if len(y) < 100:
        raise ValueError(f"{season}: fewer than 100 observations have valid cloud-screened Sentinel-2 features in this AOI.")

    # Keep labels with enough samples and representation in multiple districts.
    counts = pd.Series(y).value_counts()
    district_counts = pd.DataFrame({"label": y, "district": groups}).groupby("label")["district"].nunique()
    eligible = set(counts[counts >= 20].index) & set(district_counts[district_counts >= 2].index)
    keep = np.array([label in eligible for label in y])
    X, y, groups = X[keep], y[keep], groups[keep]
    if len(set(y)) < 2 or len(y) < 100:
        raise ValueError(f"{season}: insufficient crop classes after filtering. Eligible classes need at least 20 observations across at least two districts.")

    splitter = GroupShuffleSplit(n_splits=30, test_size=0.25, random_state=42)
    split = None
    for tr, te in splitter.split(X, y, groups):
        if len(set(y[tr])) >= 2 and len(set(y[te])) >= 2:
            split = (tr, te)
            break
    if split is None:
        raise ValueError(f"{season}: could not create a district-held-out validation split containing at least two classes in both train and test sets.")
    tr, te = split
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("rf", RandomForestClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=2,
                                      class_weight="balanced_subsample", n_jobs=-1, random_state=42))
    ])
    model.fit(X[tr], y[tr])
    pred = model.predict(X[te])
    report = classification_report(y[te], pred, output_dict=True, zero_division=0)
    model.fit(X, y)

    flat = features.reshape(features.shape[0], -1).T
    valid_flat = valid_mask.ravel()
    pred_map = np.zeros(flat.shape[0], dtype="int16")
    confidence = np.full(flat.shape[0], np.nan, dtype="float32")
    rf = model.named_steps["rf"]
    classes = rf.classes_
    for batch_start in range(0, len(flat), 50000):
        batch_end = min(batch_start + 50000, len(flat))
        idx = np.where(valid_flat[batch_start:batch_end])[0] + batch_start
        if not len(idx):
            continue
        probs = model.predict_proba(flat[idx])
        pred_map[idx] = np.argmax(probs, axis=1) + 1
        confidence[idx] = np.max(probs, axis=1)

    class_lookup = {int(i + 1): str(label) for i, label in enumerate(classes)}
    h, w = valid_mask.shape
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    season_slug = season.lower()
    class_path = out / f"crop_classification_{season_slug}_{year}.tif"
    conf_path = out / f"crop_classification_confidence_{season_slug}_{year}.tif"
    cp = profile.copy()
    cp.update(count=1, dtype="int16", nodata=0, compress="deflate")
    with rasterio.open(class_path, "w", **cp) as ds:
        ds.write(pred_map.reshape(h, w), 1)
    qp = profile.copy()
    qp.update(count=1, dtype="float32", nodata=-9999, compress="deflate")
    with rasterio.open(conf_path, "w", **qp) as ds:
        ds.write(np.where(np.isfinite(confidence), confidence, -9999).reshape(h, w), 1)

    pixel_ha = abs(profile["transform"].a * profile["transform"].e) / 10000
    valid_pixel_count = max(1, int(valid_flat.sum()))
    stats = []
    for code, label in class_lookup.items():
        n = int(np.count_nonzero(pred_map == code))
        stats.append({"season": season, "class_id": code, "crop_type": label,
                      "area_ha": n * pixel_ha, "pixels": n,
                      "area_percent": n / valid_pixel_count * 100})
    stats_df = pd.DataFrame(stats).sort_values("area_ha", ascending=False)
    stats_path = out / f"crop_class_area_{season_slug}_{year}.csv"
    stats_df.to_csv(stats_path, index=False, encoding="utf-8-sig")

    metrics = {
        "season": season, "year": int(year),
        "training_points_after_rare_class_filter": int(len(y)),
        "training_classes": int(len(classes)), "validation_points": int(len(te)),
        "validation_districts": sorted(set(groups[te])),
        "accuracy": float(accuracy_score(y[te], pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y[te], pred)),
        "macro_f1": float(f1_score(y[te], pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y[te], pred, average="weighted", zero_division=0)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y[te], pred, labels=classes).tolist(),
        "class_order": list(map(str, classes)), "features": feature_names,
        "periods": period_names, "resolution_m": resolution,
        "validation_method": "District-held-out GroupShuffleSplit; one split selected from up to 30 attempts"
    }
    metrics_path = out / f"crop_model_validation_{season_slug}_{year}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return {
        "season": season, "class_path": class_path, "confidence_path": conf_path,
        "stats_path": stats_path, "metrics_path": metrics_path, "stats": stats_df,
        "metrics": metrics, "class_lookup": class_lookup, "profile": profile,
        "class_map": pred_map.reshape(h, w), "confidence": confidence.reshape(h, w),
        "valid_mask": valid_mask, "training_points": int(len(y)),
        "classes": int(len(classes)), "resolution_m": resolution
    }


def run_aoi_crop_classification(aoi, year, max_cloud, client_id, client_secret, gpkg_path, output_dir):
    """Train separate Rabi and Kharif crop models and produce two AOI maps."""
    if int(year) != 2023:
        raise ValueError("The supplied crop ground-truth labels are from 2023. For scientifically matched training, select 2023. Other years require a separately validated temporal-transfer model.")
    if not Path(gpkg_path).exists():
        raise FileNotFoundError("ground_truth_clean.gpkg is missing. Add your private cleaned survey GeoPackage to data/processed.")

    # Retrieve the common annual phenology feature stack once, then fit independent
    # season-specific models using only matching survey Season_clean labels.
    features, valid_mask, profile, feature_names, period_names, resolution = _build_feature_stack(
        aoi, year, max_cloud, client_id, client_secret
    )
    gt = gpd.read_file(gpkg_path, layer="ground_truth")
    district_col = "District_clean" if "District_clean" in gt.columns else "District"
    required = ["Description_clean", "Land_clean", "Season_clean", "Date_clean", district_col]
    for col in required:
        if col not in gt.columns:
            raise ValueError(f"Required training field '{col}' is missing from ground_truth_clean.gpkg.")
    gt = gt[(gt["Land_clean"].astype(str).str.strip().str.casefold() == "cropland") & gt["Description_clean"].notna()].copy()
    gt["Date_clean"] = pd.to_datetime(gt["Date_clean"], errors="coerce")
    gt = gt[gt["Date_clean"].dt.year == int(year)]
    gt["Season_clean"] = gt["Season_clean"].astype(str).str.strip().str.title()
    gt = gpd.GeoDataFrame(gt, geometry="geometry", crs=gt.crs).to_crs(profile["crs"])
    aoi_proj = gpd.GeoDataFrame(geometry=[aoi], crs="EPSG:4326").to_crs(profile["crs"]).geometry.iloc[0]
    gt = gt[gt.geometry.within(aoi_proj)].copy()
    if gt.empty:
        raise ValueError("No 2023 cropland survey observations fall inside this AOI.")

    results = {}
    errors = {}
    for season in ("Rabi", "Kharif"):
        try:
            results[season] = _fit_one_season(
                season, features, valid_mask, profile, feature_names, period_names,
                resolution, gt, output_dir, int(year)
            )
        except Exception as exc:
            errors[season] = str(exc)
    if not results:
        raise ValueError("Neither seasonal model could be trained. " + " | ".join(f"{k}: {v}" for k, v in errors.items()))
    return {"seasons": results, "errors": errors, "year": int(year),
            "resolution_m": resolution, "feature_periods": period_names}
