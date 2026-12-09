PAKISTAN CROP INTELLIGENCE DASHBOARD - VERSION 2

Version 2 includes the existing ground-truth Crop/LULC workflows and a new Copernicus Sentinel-2 L2A crop-health module.

CREDENTIALS
1. Create a server-side OAuth client in Copernicus Data Space user settings.
2. Copy .streamlit\secrets.toml.example to .streamlit\secrets.toml.
3. Add your Copernicus client ID and client secret.
4. NEVER upload .streamlit\secrets.toml to GitHub. .gitignore excludes it.

SATELLITE WORKFLOW
- User draws or uploads an AOI.
- User selects year and maximum scene cloud cover.
- App retrieves monthly Sentinel-2 L2A data through the Copernicus Sentinel Hub Process API.
- Scene Classification Layer masking excludes no-data, cloud shadow, clouds, cirrus and snow.
- NDVI and EVI are calculated; annual median GeoTIFFs, monthly graphs and indicative vegetation-health area statistics are produced.
- Crop ground-truth observations can be shown as reference points where the private survey GeoPackage is installed.

LOCAL SETUP
1. Keep your Python 3.11 venv.
2. Activate it: venv\Scripts\activate
3. Install: python -m pip install -r requirements.txt
4. Configure .streamlit\secrets.toml.
5. Run: python -m streamlit run app.py
6. Open http://localhost:8501

GROUND TRUTH
Keep your private file at data\processed\ground_truth_clean.gpkg (layer: ground_truth). It is not included in the public-ready package. Satellite health processing can run without it; ground-truth crop reference and local Voronoi workflows cannot.

GITHUB / STREAMLIT COMMUNITY CLOUD
- Upload source files only. Do not upload secrets, the private GeoPackage, or outputs.
- Deploy app.py from your GitHub repository using Streamlit Community Cloud.
- Paste the [copernicus] TOML section into App settings / Advanced settings / Secrets.
- Public users use the app owner's Copernicus account and share its quota.

SCIENTIFIC LIMITATIONS
NDVI/EVI measure vegetation greenness/condition, not crop identity. Health classes are indicative thresholds, not crop-specific calibrated stress diagnoses. The survey data are points, not field boundaries. Crop labels are shown as reference observations; the app does not claim crop-specific area from these points. Crop-specific area requires a separately validated satellite crop-classification model.

See README.md for the full setup and deployment guide.
