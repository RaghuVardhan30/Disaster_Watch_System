# DisasterWatch

Flood and wildfire risk prediction prototype built with FastAPI, scikit-learn and Leaflet.

**Live demo:** https://disaster-watch-system.onrender.com
(Free hosting, so the first load may take about a minute.)

## Features
- **Flood risk:** trained machine learning model near the training location, rule-based index elsewhere
- **Rainfall prediction:** 7-day rain-chance cards from Open-Meteo's best-match model, shown as percentages
- **Wildfire analysis:** weather-based risk index, plus optional NASA FIRMS satellite hotspots
- **Risk heatmap:** flood and wildfire risk on a 5x5 location grid
- **Map summary:** highest 7-day maximum temperature and daily rainfall amount for the searched area beside the map
- **Satellite view:** switch the Leaflet map between OpenStreetMap and Esri World Imagery
- **Current weather:** live temperature, humidity, wind and precipitation from Open-Meteo
- **Location analysis:** search by place or coordinates, compare locations and find low-lying ground
- **Score explanations:** shows the weather and terrain conditions behind the risk
- **Alerts:** high and critical risk and heavy rain warnings, with history, browser notifications and optional Telegram messages
- **Chatbot:** answers questions about risk, rain, weather and model results
- **Model lab:** charts comparing model performance

## Data science
- **Data:** 2000–2025 daily weather and modelled river discharge
- **Feature engineering:** lags, rolling rainfall totals and seasonal encoding
- **Rainfall regression:** Ridge, Random Forest and Gradient Boosting, compared with two baselines
- **Flood classification:** Logistic Regression, Random Forest and Gradient Boosting
- **Validation:** time-series cross-validation, with 2020–2025 held out for testing
- **Explainability:** permutation importance
- **Unsupervised learning:** K-means weather types and Isolation Forest anomaly detection
- **NLP:** TF-IDF and Logistic Regression intent classifier

## Project structure
| File | Purpose |
|---|---|
| `app.py` | API, web server and alerts |
| `risk.py` | Weather data and risk scoring |
| `pipeline.py` | Model training and evaluation |
| `chat.py` | Chatbot |
| `static/` | Dashboard and model lab |
| `tests/` | Unit tests |

## Latest dashboard changes
- The Rainfall prediction page shows seven daily rain chances as percentages, using the highest hourly precipitation probability for each day.
- The map has a Street / Satellite layer selector. Satellite uses Esri World Imagery.
- Searching a place or clicking the map updates a side panel with the highest forecast temperature and highest forecast rainfall amount for the next seven days.
- Current weather uses Open-Meteo's live current conditions rather than daily maximum or mean values.
- Forecast requests use Open-Meteo's `best_match` model.

## Run locally
Requires Python 3.10+ and an internet connection.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app:app
```

Open http://127.0.0.1:8000.

Optional: copy `.env.example` to `.env` to add a [FIRMS key](https://firms.modaps.eosdis.nasa.gov/api/map_key/), Telegram settings or watched locations.

## Train the models
```bash
python pipeline.py 26.14 91.74
```
Then open the Model lab at `/lab`. The trained flood model is used only within 0.5 degrees of this point.

## Tests
```bash
python -m pytest
```

## Deployment
Hosted on Render.
- Build: `pip install -r requirements.txt`
- Start: `uvicorn app:app --host 0.0.0.0 --port $PORT`

## Limitations
- The flood target is *modelled* river discharge (GloFAS) above its 95th percentile, not observed floods.
- Training uses historical weather data, while live inputs come from a forecast model.
- Weather forecasts are probabilistic and can differ from Google Weather because providers use different models, locations, update times and data sources.
- Risk index weights are hand-chosen and not validated.
- The chatbot handles a fixed set of topics and is not a generative AI model.
- On free hosting, alert checks pause while the app sleeps and alert history can reset.
- This is not for safety decisions. Follow official warnings.