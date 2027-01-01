# DisasterWatch 🌦️

**A weather-based flood and wildfire risk monitoring system built with Python, FastAPI and Machine Learning.**

[Live Demo](https://disaster-watch-system-project.onrender.com) · [Report an Issue](../../issues)

> Note: The application is hosted on Render's free tier. It may take around a minute to respond when the service has been inactive.

---

## About the Project

Natural disasters can develop quickly, and having access to weather information and location-based risk indicators can help people understand potentially dangerous conditions.

DisasterWatch was built as a project to explore how weather data, machine learning and geographical visualization can be combined into a single application.

The application allows users to search for a location, view current weather conditions, explore flood and wildfire risk, and check upcoming rainfall forecasts.

It also includes a small chatbot, an alert system and a model evaluation page.

This is an experimental project. Its predictions are intended for learning and exploration, not as a replacement for official disaster warnings.

## Application Reference Screenshots

### Dashboard

![DisasterWatch Dashboard](docs/images/dashboard.png)

### Location Risk Analysis

![Location Risk Analysis](docs/images/location-risk-analysis.png)

### Wildfire Monitoring

![Wildfire Analysis](docs/images/wildfire-analysis.png)

---

## What can you do with it?

- **Check flood risk:** Explore location-based flood risk using a trained classifier near its training location and a rule-based risk index elsewhere.
- **View rainfall forecasts:** Check daily rain probabilities for the next seven days.
- **Explore wildfire conditions:** Calculate a weather-based wildfire risk index and optionally view NASA FIRMS satellite hotspots.
- **Compare locations:** Search for different places or enter coordinates to compare their conditions.
- **Explore the map:** Switch between street and satellite imagery and view a 5×5 risk grid.
- **Understand the results:** See which weather and terrain conditions contribute to a risk score.
- **Receive alerts:** View high-risk and heavy-rain alerts, with optional browser notifications and Telegram integration.
- **Ask the chatbot:** Get answers about weather, rainfall and the application's risk results.
- **Explore the models:** View charts comparing the performance of the machine learning models.

## How it works

The application retrieves weather information from Open-Meteo and uses it to calculate risk indicators.

For flood prediction, historical weather and modelled river discharge data are used during training. The trained model is applied within a limited geographical area around its training location.

For other locations, the application uses a rule-based approach rather than applying the trained classifier everywhere.

The wildfire module calculates risk from weather conditions and can optionally display satellite hotspot information from NASA FIRMS.

### Basic workflow

1. The user searches for a location or selects a point on the map.
2. Weather and forecast information is retrieved.
3. The application processes the available weather and location information.
4. Risk scores and predictions are calculated.
5. Results are displayed through the dashboard, maps and charts.

---

## Machine Learning and Data Processing

Multiple algorithms were explored and compared against simpler baseline approaches rather than relying on a single model.

| Task | Models explored |
|---|---|
| Rainfall regression | Ridge, Random Forest, Gradient Boosting |
| Flood classification | Logistic Regression, Random Forest, Gradient Boosting |
| Weather clustering | K-Means |
| Anomaly detection | Isolation Forest |
| Chatbot intent classification | TF-IDF + Logistic Regression |

### Data preparation

The modelling pipeline includes:

- Historical daily weather and modelled river discharge data from 2000–2025.
- Lag-based weather features.
- Rolling rainfall totals.
- Seasonal feature encoding.
- Time-series cross-validation.
- A held-out testing period covering 2020–2025.
- Permutation importance for feature analysis.

### Model evaluation

The Model Lab page contains visual comparisons of the evaluated models.

The evaluation focuses on regression and classification performance, with baseline comparisons to understand whether the more complex models actually improve the results.

**Important:** The flood target is based on modelled river discharge exceeding its 95th percentile. It is not a dataset of independently verified flood events.

---

## Technology Stack

| Area | Technologies |
|---|---|
| Backend | Python, FastAPI |
| Machine Learning | scikit-learn |
| Data Processing | Pandas, NumPy |
| Visualization | Leaflet, JavaScript |
| Weather Data | Open-Meteo |
| Satellite Hotspots | NASA FIRMS |
| Map Layers | OpenStreetMap, Esri World Imagery |
| Testing | Pytest |
| Deployment | Render |

---

## Project Structure

![DisasterWatch Project Structure](docs/images/project-structure.png)

---

## Running the Project Locally

### 1. Clone the repository

```bash
git clone <your-github-repository-url>
cd DisasterWatch
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

For Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

If you want to use optional integrations, copy `.env.example` to `.env` and add the required settings.

These can include:

- NASA FIRMS API key
- Telegram bot token
- Telegram chat ID
- Watched locations

Do not commit your actual `.env` file or API keys to GitHub.

### 5. Start the application

```bash
uvicorn app:app --reload
```

Open the application:

http://127.0.0.1:8000

---

## Training the Models

To train the models using the specified coordinates:

```bash
python pipeline.py 26.14 91.74
```

The trained flood model is only used within 0.5 degrees of the specified training location.

After training, visit:

```text
http://127.0.0.1:8000/lab
```

to explore the model evaluation results.

---

## Running Tests

Run the test suite using:

```bash
python -m pytest
```

---

## Deployment

The application is deployed using Render.

**Build command:**

```bash
pip install -r requirements.txt
```

**Start command:**

```bash
uvicorn app:app --host 0.0.0.0 --port $PORT
```

Live application:

https://disaster-watch-system-project.onrender.com

---

## Current Limitations

There are a few things worth keeping in mind when using this project:

- The flood model uses modelled river discharge as its training target, not confirmed historical flood observations.
- The trained flood classifier is restricted to a small area around its training location.
- Live weather inputs and historical training data may come from different weather models.
- The wildfire score uses manually selected weather-based weights and has not been independently validated.
- Satellite hotspot availability depends on the optional FIRMS integration.
- The chatbot uses a predefined intent classification approach. It is not a generative AI assistant.
- Render's free hosting may put the application to sleep, which can delay the first request.
- Alert history may not persist across service restarts.

**Please do not use the predictions as the basis for emergency or evacuation decisions. Always follow official weather and disaster management advisories.**

---

## Future Improvements

Potential improvements to explore:

- Incorporating verified historical flood-event datasets.
- Improving model generalization across different geographical regions.
- Adding more detailed historical risk analysis.
- Improving alert delivery and persistent alert storage.
- Exploring more advanced location-based prediction methods.
- Adding additional validation and monitoring for the deployed models.
