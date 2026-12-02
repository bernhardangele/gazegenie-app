# GazeGenie

A versatile tool for parsing, cleaning, aligning, and analysing fixations from eye-tracking reading experiments — supporting EyeLink `.asc` + `.ias` files (including multi-period Experiment Builder sessions), custom CSV/OCR stimuli, classical and DIST / DIST-Ensemble Wisdom-of-Crowds line-assignment algorithms, reading measures, and real-time animated GIF/APNG playback & fixation step-through.

## Run in GitHub Codespaces (1-Click)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/bernhardangele/gazegenie-app?quickstart=1)

Clicking the badge above launches a pre-built 8 GB RAM container from `ghcr.io/bernhardangele/gazegenie-app:latest` with the `ABREV*.asc` example files ready and opens the GazeGenie web GUI automatically on port `8080`.

## Run via Docker (GHCR)

> Note: After the first GitHub Actions build completes, set the package visibility for `ghcr.io/bernhardangele/gazegenie-app` to **Public** in GitHub Package settings so anyone (and Google Cloud Run) can pull it without authentication.

```bash
mkdir -p results
docker run --name gazegenie -p 8080:8080 -v "$PWD/results:/app/results" ghcr.io/bernhardangele/gazegenie-app:latest
```

Open `http://localhost:8080` in your browser.

## Deploy to Google Cloud Run

```bash
gcloud run deploy gazegenie \
  --image ghcr.io/bernhardangele/gazegenie-app:latest \
  --region europe-west1 \
  --memory 4Gi \
  --cpu 2 \
  --timeout 3600 \
  --session-affinity \
  --allow-unauthenticated
```

## Deploy to Azure Container Apps

```bash
az containerapp up \
  --name gazegenie \
  --image ghcr.io/bernhardangele/gazegenie-app:latest \
  --ingress external \
  --target-port 8080 \
  --cpu 2 \
  --memory 4Gi
```

## Local Installation & CLI

```bash
pip install -r requirements.txt
pip install -e .
streamlit run app.py
```

CLI examples:

```bash
gazegenie inspect -i testfiles/ABREV1.asc
gazegenie run -i testfiles/ABREV1.asc -o results/abrev1 --algo slice,DIST
gazegenie animate --results results/abrev1 --format gif
```
