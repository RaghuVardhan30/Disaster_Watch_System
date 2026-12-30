"""Data fetching and risk scoring."""
import csv, io, math, os
from pathlib import Path
import httpx, joblib

FORECAST = "https://api.open-meteo.com/v1/forecast"
DAILY = "precipitation_sum,temperature_2m_max,relative_humidity_2m_mean,wind_speed_10m_max"
CURRENT = "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation"
HOURLY = "precipitation_probability,precipitation"
MODEL_PATH = Path(__file__).parent / "model.joblib"
PAST = 30

def clamp(x): return max(0.0, min(1.0, x))

def level(score):
    return "critical" if score >= 75 else "high" if score >= 50 else "moderate" if score >= 25 else "low"

FLOOD_FEATURES = ["rain_1d","rain_2d","rain_3d","rain_7d","rain_14d","rain_30d","max_7d","wet_days_14d","season_sin","season_cos"]

def features(rain, i, month):
    last = lambda n: rain[i-n+1:i+1]
    angle = 2*math.pi*month/12
    return [sum(last(n)) for n in (1, 2, 3, 7, 14, 30)] + [
        max(last(7)), sum(v > 2.5 for v in last(14)), math.sin(angle), math.cos(angle)]

def flood_rule(rain, i, elevation):
    s = 0.45*clamp(sum(rain[i:i+3])/200) + 0.35*clamp(sum(rain[i-6:i+1])/300) + 0.2*clamp(1-elevation/300)
    # low ground alone is not a flood: scale by how wet it actually is
    wet = clamp(sum(rain[i-6:i+3])/60)
    return round(100*s*wet)

def fire_score(temp, humidity, wind, rain7):
    s = 0.35*clamp((temp-20)/22) + 0.35*clamp((80-humidity)/65) + 0.3*clamp(wind/40)
    return round(100*s*(1-clamp(rain7/50)))

def flood_model(lat, lon, rain, i, month):
    """Trained model probability, only near the place it was trained on."""
    if not MODEL_PATH.exists(): return None
    m = joblib.load(MODEL_PATH)
    if math.dist((lat, lon), (m["lat"], m["lon"])) > 0.5: return None
    return round(100*m["model"].predict_proba([features(rain, i, month)])[0][1])

async def fetch(points):
    params = {"latitude": ",".join(f"{a:.4f}" for a, _ in points),
              "longitude": ",".join(f"{b:.4f}" for _, b in points),
              "daily": DAILY, "current": CURRENT, "hourly": HOURLY,
              "past_days": PAST, "forecast_days": 7, "timezone": "auto",
              "models": "best_match"}
    async with httpx.AsyncClient(timeout=30) as c:
        r = await c.get(FORECAST, params=params)
        r.raise_for_status()
    data = r.json()
    return data if isinstance(data, list) else [data]

def assess(d, lat, lon):
    day = d["daily"]
    current = d.get("current", {})
    clean = lambda k: [v or 0 for v in day[k]]
    rain, temp = clean("precipitation_sum"), clean("temperature_2m_max")
    hum, wind = clean("relative_humidity_2m_mean"), clean("wind_speed_10m_max")
    i = PAST
    month = int(day["time"][i][5:7])
    ml = flood_model(lat, lon, rain, i, month)
    flood = ml if ml is not None else flood_rule(rain, i, d.get("elevation", 100))
    fire = fire_score(temp[i], hum[i], wind[i], sum(rain[i-6:i+1]))
    band = lambda x: "High" if x >= 0.66 else "Moderate" if x >= 0.33 else "Low"
    r3, r7, elev = sum(rain[i:i+3]), sum(rain[i-6:i+1]), d.get("elevation", 100)
    factors = {
        "flood": [["Rain, next 3 days", f"{r3:.0f} mm", band(r3/200)],
                  ["Rain, past 7 days", f"{r7:.0f} mm", band(r7/300)],
                  ["Low-lying ground", f"{elev:.0f} m elevation", band(1-elev/300)]],
        "fire": [["Temperature", f"{temp[i]} °C", band((temp[i]-20)/22)],
                 ["Dry air", f"{hum[i]}% humidity", band((80-hum[i])/65)],
                 ["Wind", f"{wind[i]} km/h", band(wind[i]/40)],
                 ["Recent rain (lowers risk)", f"{r7:.0f} mm", band(r7/50)]]}
    probabilities = [None] * 7
    if d.get("hourly", {}).get("time"):
        hourly = d["hourly"]
        for date_index, date in enumerate(day["time"][i:i+7]):
            values = [p for t, p in zip(hourly["time"], hourly["precipitation_probability"])
                      if t[:10] == date and p is not None]
            probabilities[date_index] = round(max(values)) if values else None
    return {"factors": factors, "elevation": elev, "lat": lat, "lon": lon, "flood": flood, "fire": fire,
            "flood_level": level(flood), "fire_level": level(fire),
            "method": "trained model" if ml is not None else "rule-based index",
            "today": {"rain": current.get("precipitation", rain[i]), "temp": current.get("temperature_2m", temp[i]),
                      "humidity": current.get("relative_humidity_2m", hum[i]),
                      "wind": current.get("wind_speed_10m", wind[i])},
            "forecast": [{"date": t, "rain": r, "temperature": x, "probability": p}
                         for t, r, x, p in zip(day["time"][i:], rain[i:], temp[i:], probabilities)]}

async def hotspots(lat, lon):
    key = os.getenv("FIRMS_KEY")
    if not key: return {"enabled": False, "points": []}
    box = f"{lon-2},{lat-2},{lon+2},{lat+2}"
    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/VIIRS_SNPP_NRT/{box}/2"
    async with httpx.AsyncClient(timeout=30) as c:
        r = await c.get(url)
        r.raise_for_status()
    pts = [{"lat": float(x["latitude"]), "lon": float(x["longitude"]), "date": x["acq_date"]}
           for x in csv.DictReader(io.StringIO(r.text))
           if x.get("latitude") and x.get("confidence") != "l"]
    return {"enabled": True, "points": pts}
