# Pakistan Crop Intelligence — Version 2

Streamlit + GeoPandas + Folium dashboard for:

1. Ground-truth Crop and LULC exploratory mapping (existing Version 1 workflow).
2. Copernicus Sentinel-2 L2A crop-health monitoring for a user-drawn or uploaded AOI.
3. Supervised crop-type mapping with Random Forest, using survey `Description_clean` labels and seasonal Sentinel-2 reflectance features.

## Version 2 satellite workflow

The Process API evalscript uses a single Sentinel-2 L2A input datasource containing B02, B04, B08, SCL and dataMask. This avoids creating a second, undefined datasource for the mask bands.

- Draw/upload an AOI (Shapefile components, KML, KMZ, GeoJSON).
- Select a year and maximum scene cloud-cover threshold.
- The app authenticates to Copernicus Data Space with an OAuth client stored in Streamlit Secrets.
- It requests monthly Sentinel-2 L2A observations, applies a Scene Classification Layer cloud/shadow/snow mask, and calculates NDVI and EVI.
- It creates annual median NDVI/EVI GeoTIFFs, an indicative NDVI health-class GeoTIFF, monthly time-series CSV, and health-class area CSV.
- Maps include Esri satellite/OSM basemaps, AOI boundary, NDVI/EVI/health raster overlays, and available survey crop reference points.


## Version 2.1 supervised crop classification

- Uses only records where `Land_clean` is Cropland and `Description_clean` contains the crop label. Crop labels are not merged automatically.
- The supplied survey labels are from 2023, so this initial model requires 2023 imagery. It does not claim that a 2023-trained model is validated for other years.
- Retrieves four seasonal Sentinel-2 L2A composites (Q1–Q4) and samples Blue, Green, Red, NIR, SWIR1 and SWIR2 reflectance at survey points.
- Trains a Random Forest model and attempts a district-held-out validation split to reduce spatial leakage.
- Rare labels are excluded from the initial model if they have fewer than 20 AOI samples or occur in fewer than two districts. This filter is explicit and reported; it does not rename or merge crop classes.
- Outputs a crop-class GeoTIFF, prediction-confidence GeoTIFF, crop-wise predicted area CSV and class-wise validation metrics JSON.
- Requires at least 100 crop observations in the AOI and sufficient class/district representation. Some small AOIs will correctly fail with an explanatory message.

**Interpretation:** the predicted crop map and area statistics are model estimates, not surveyed field boundaries. District-held-out validation within one AOI is a first validation step, not proof of national accuracy. Independent field validation and testing in additional regions/seasons are required before operational use.

## 1. Create a Copernicus OAuth client

1. Sign in to [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/).
2. Open your user settings/dashboard and find **OAuth clients**.
3. Create a client for this server-side application (not a browser/SPA client).
4. Copy the Client ID and Client Secret immediately and keep them private.

The application uses the official CDSE OAuth token endpoint and Sentinel Hub Process API. Tokens are requested server-side and are not shown to app users.

## 2. Local setup (Windows)

From the project folder, activate your existing Python 3.11 environment:

```cmd
venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create `.streamlit\secrets.toml` by copying `.streamlit\secrets.toml.example`, then replace the placeholders:

```toml
[copernicus]
client_id = "YOUR_CLIENT_ID"
client_secret = "YOUR_CLIENT_SECRET"
```

**Never commit `.streamlit/secrets.toml` to GitHub.** The `.gitignore` file excludes it.

Run:

```cmd
python -m streamlit run app.py
```

Open `http://localhost:8501`.

## 3. Ground-truth dataset

For the local Crop/LULC ground-truth module, place your private cleaned GeoPackage here:

`data/processed/ground_truth_clean.gpkg`

Layer name: `ground_truth`.

The dataset is intentionally not included in this source package. It contains the supplied survey records and should remain private unless you have permission to publish it. Without the GeoPackage, Copernicus crop-health analysis still runs, but local Crop/LULC ground-truth mapping and supervised crop-model training are unavailable. For a public deployment, keep the survey dataset in a private, access-controlled data store or provide an authenticated admin-only data upload workflow; do not commit it to a public repository.

## 4. Deploy publicly with Streamlit Community Cloud

1. Create a **public GitHub repository** and upload the project source files. Do not upload the ground-truth GeoPackage, local `secrets.toml`, or generated outputs.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and connect your GitHub account.
3. Create an app using your repository, branch, and `app.py` as the entrypoint.
4. In deployment **Advanced settings → Secrets**, paste the TOML contents shown above with your real Copernicus credentials.
5. Deploy and test a small AOI before sharing the public URL.

The app uses the deployment owner's Copernicus credentials. Public visitors do not need their own credentials. All visitors share the same Copernicus account quota and the hosting app's compute resources. Monitor usage and apply additional authentication/rate limits before high-traffic production use.

## 5. Processing limits and scientific interpretation

- The satellite module makes up to 12 monthly Process API requests per run (one per month) and caps the output grid at approximately 810,000 pixels. Larger AOIs are processed at a coarser output resolution or rejected if the cap is exceeded.
- Months without usable imagery are skipped. A year with no valid observations will return a clear message.
- NDVI/EVI measure vegetation greenness/condition; they do not identify crop species.
- Health labels use indicative NDVI thresholds: `<0.20` low, `0.20–0.39` moderate, `0.40–0.59` good, and `>=0.60` high vegetation. These are not crop-specific calibrated stress thresholds.
- Crop labels shown on the satellite maps come from the 2022–2023 ground-truth survey and are reference observations, not automatic classifications for the selected year.
- The survey is point-based, not field-boundary polygons. Therefore the app reports crop sample counts and NDVI-health-class area, not confirmed crop-specific area. A validated crop-specific area product requires a separately trained and validated satellite classification model with suitable field-level reference data.
- Sentinel-2 L2A native visible/NIR bands are 10 m. The app may increase output pixel size for large AOIs to respect public-hosting limits.

## 6. Main outputs

- `sentinel2_ndvi_median_YEAR.tif`
- `sentinel2_evi_median_YEAR.tif`
- `sentinel2_crop_health_YEAR.tif`
- `sentinel2_monthly_ndvi_evi_YEAR.csv`
- `sentinel2_crop_health_area_YEAR.csv`

Generated files are saved under `outputs/satellite/` and `outputs/crop_classification/` and can be downloaded from the dashboard.

Supervised classification outputs:
- `crop_classification_2023.tif`
- `crop_classification_confidence_2023.tif`
- `crop_class_area_2023.csv`
- `crop_model_validation_2023.json`

## Version 2.2 seasonal crop classification
The supervised crop-mapping module now trains separate Rabi and Kharif Random Forest models for the selected AOI. Each model uses only survey observations whose `Season_clean` label matches that season, and produces its own crop-class GeoTIFF, confidence GeoTIFF, crop-area CSV, validation JSON, map, graph and validation metrics. The shared Sentinel-2 feature stack is retrieved once and reused by both seasonal models. The initial training year remains 2023 to match the supplied field-survey labels.
