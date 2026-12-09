# GitHub + Streamlit Community Cloud deployment

## Before publishing

- Keep `.streamlit/secrets.toml` private. Only commit `.streamlit/secrets.toml.example`.
- Keep `data/processed/ground_truth_clean.gpkg`, Excel survey files, shapefiles and `outputs/` out of GitHub.
- The public source code can run Sentinel-2 NDVI/EVI without the survey GeoPackage. Ground-truth mapping and supervised crop-model training need the private GeoPackage.
- Do not expose the private GeoPackage through a public download URL. For a public crop-classification service, connect a private access-controlled data store or build an authenticated administrator upload workflow first.
- The Copernicus OAuth client secret must be added in Streamlit Community Cloud → App settings → Secrets, not in GitHub.

## Create and push a repository (Windows CMD)

Install Git for Windows first, then open CMD in the extracted project folder:

```cmd
git --version
cd C:\Users\hp\PAKISTAN_CROP_INTELLIGENCE_V2
git init
git add .
git status
```

Review `git status`. Confirm that `.streamlit/secrets.toml`, `data/processed/ground_truth_clean.gpkg`, any Excel survey file, and generated outputs are NOT listed. If any private file is listed, stop and fix `.gitignore` before continuing.

Then create an empty repository on GitHub (for example `pakistan-crop-intelligence`) and run, replacing the URL with the repository URL you actually create:

```cmd
git branch -M main
git commit -m "Initial Pakistan Crop Intelligence V2.1"
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

GitHub will request authentication. Use Git Credential Manager or a GitHub-supported sign-in flow; never paste a personal access token into source code or chat.

## Deploy

1. Sign in to https://share.streamlit.io/ with the GitHub account that owns or can access the repository.
2. Create app → select repository → branch `main` → main file path `app.py`.
3. Open app settings → Secrets and add:

```toml
[copernicus]
client_id = "YOUR_COPERNICUS_CLIENT_ID"
client_secret = "YOUR_COPERNICUS_CLIENT_SECRET"
```

4. Deploy, then test a small AOI and confirm the Copernicus service, NDVI/EVI outputs and download buttons.

## Public deployment limitation

This repository excludes the private ground-truth dataset by design. A public deployment therefore cannot train the supervised crop model until the app is connected to a private, access-controlled source for `ground_truth_clean.gpkg` or an authenticated admin-only upload is implemented. Do not make the dataset public just to make the app work.

## Seasonal crop maps (V2.2)
The supervised crop mapping interface displays separate Rabi and Kharif maps and season-specific statistics and validation outputs. The private ground-truth GeoPackage is still required for training and must not be committed to the public repository.
