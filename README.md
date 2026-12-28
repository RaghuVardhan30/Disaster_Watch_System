# DisasterWatch
Flood and wildfire early-warning prototype: FastAPI, scikit-learn, Leaflet.

## Features
- 7-day rainfall forecast (from Open-Meteo)
- Flood risk: rule-based index, or a Random Forest you train on historical data
- Wildfire weather index, plus NASA FIRMS satellite hotspots (free key)
- Location heatmap (5x5 grid) with Street/Satellite basemaps and Rainfall/Temperature overlays
- Alerts every 30 minutes, logged and optionally sent to Telegram

## Run (Python 3.10+)
    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn app:app
Open http://127.0.0.1:8000. Internet is required.

Optional: copy `.env.example` to `.env` and add keys
([FIRMS key](https://firms.modaps.eosdis.nasa.gov/api/map_key/)).

## Data science pipeline
    python pipeline.py 26.14 91.74
Then open http://127.0.0.1:8000/lab

- Data: 2000-2025 daily weather and river discharge, cached to CSV
- Feature engineering: lags, rolling totals, seasonal encoding
- Rainfall regression: Ridge, random forest, gradient boosting, against two baselines
- Flood classification: logistic regression, random forest, gradient boosting
- Validation: time-series cross-validation; model and threshold chosen before testing on 2020-2025
- Explainability: permutation importance
- Unsupervised: K-means weather types, Isolation Forest anomalies

The flood model is used on the map only within 0.5 degrees of the training point.

## Chatbot
A TF-IDF + logistic regression intent classifier answers questions about the selected location. It handles a fixed set of topics and is not a general-purpose LLM.

## Tests
    python -m pytest

## Limitations
- Labels are *modelled* river discharge (GloFAS) above its 95th percentile, not observed floods.
- Training uses reanalysis rain up to the prediction day; live inputs come from a forecast model.
- Index weights are hand-chosen and not validated.
- Not for safety decisions.

