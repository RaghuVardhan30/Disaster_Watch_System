"""Data science pipeline. Usage: python pipeline.py 26.14 91.74"""
import json, sys
from pathlib import Path
import httpx, joblib, numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              IsolationForest, RandomForestClassifier, RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, recall_score)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from risk import FLOOD_FEATURES, MODEL_PATH, features

ROOT = Path(__file__).parent
WEATHER = ["precipitation_sum", "temperature_2m_max", "relative_humidity_2m_mean",
           "wind_speed_10m_max", "surface_pressure_mean"]
SPLIT = "2020-01-01"

def load(lat, lon):
    cache = ROOT / f"data_{lat}_{lon}.csv"
    if cache.exists(): return pd.read_csv(cache, index_col=0, parse_dates=True)
    span = {"latitude": lat, "longitude": lon, "start_date": "2000-01-01",
            "end_date": "2025-12-31", "timezone": "auto"}
    frames = []
    for url, cols in (("https://archive-api.open-meteo.com/v1/archive", WEATHER),
                      ("https://flood-api.open-meteo.com/v1/flood", ["river_discharge"])):
        r = httpx.get(url, params={**span, "daily": ",".join(cols)}, timeout=180)
        r.raise_for_status()
        d = r.json()["daily"]
        frames.append(pd.DataFrame(d).set_index("time"))
    df = frames[0].join(frames[1], how="inner").astype(float)
    df.index = pd.to_datetime(df.index)
    df.to_csv(cache)
    return df

def rainfall(df):
    """Predict tomorrow's rain; compare with simple baselines."""
    X = df[WEATHER].copy()
    for lag in (1, 2, 3): X[f"rain_lag{lag}"] = df.precipitation_sum.shift(lag)
    X["rain_7d"] = df.precipitation_sum.rolling(7).sum()
    X["season_sin"] = np.sin(2*np.pi*df.index.dayofyear/365.25)
    X["season_cos"] = np.cos(2*np.pi*df.index.dayofyear/365.25)
    data = X.assign(y=df.precipitation_sum.shift(-1)).dropna()
    tr, te = data[data.index < SPLIT].iloc[:-1], data[data.index >= SPLIT]
    clim = tr.y.groupby(tr.index.month).mean()
    preds = {"Baseline: same as today": te.precipitation_sum,
             "Baseline: monthly average": clim.reindex(te.index.month).to_numpy()}
    for name, m in (("Ridge regression", make_pipeline(StandardScaler(), Ridge())),
                    ("Random forest", RandomForestRegressor(150, min_samples_leaf=10, n_jobs=-1, random_state=1)),
                    ("Gradient boosting", HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, random_state=1))):
        preds[name] = np.clip(m.fit(tr.drop(columns="y"), tr.y).predict(te.drop(columns="y")), 0, None)
    return [{"model": n, "mae": float(mean_absolute_error(te.y, p)),
             "rmse": float(mean_squared_error(te.y, p) ** 0.5)} for n, p in preds.items()]

def flood(df):
    """Will river flow exceed its 95th percentile in the next 3 days?"""
    rain = df.precipitation_sum.fillna(0).tolist()
    q = df.river_discharge
    limit = q[q.index < SPLIT].quantile(0.95)
    rows, y, dates = [], [], []
    for i in range(29, len(df)-3):
        nxt = q.iloc[i+1:i+4]
        if nxt.isna().any(): continue
        rows.append(features(rain, i, df.index[i].month))
        y.append(int(nxt.max() > limit))
        dates.append(df.index[i])
    X, y, dates = np.array(rows), np.array(y), pd.DatetimeIndex(dates)
    tr = dates < pd.Timestamp(SPLIT) - pd.Timedelta(days=3)
    te = dates >= SPLIT
    if y[tr].sum() < 20 or y[te].sum() == 0:
        sys.exit("Too few high-flow days here. Pick a point on a larger river.")
    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
        "Random forest": RandomForestClassifier(200, min_samples_leaf=10, class_weight="balanced", n_jobs=-1, random_state=1),
        "Gradient boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, random_state=1)}
    # choose model and alert threshold using training years only
    cv = {}
    for name, m in models.items():
        truth, prob = [], []
        for a, b in TimeSeriesSplit(5, gap=3).split(X[tr]):
            if len(set(y[tr][a])) < 2: continue
            prob += list(m.fit(X[tr][a], y[tr][a]).predict_proba(X[tr][b])[:, 1])
            truth += list(y[tr][b])
        grid = np.linspace(0.1, 0.9, 17)
        t = max(grid, key=lambda g: f1_score(truth, np.array(prob) >= g, zero_division=0))
        cv[name] = (average_precision_score(truth, prob), float(t))
    results = []
    for name, m in models.items():
        p = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        hit = p >= cv[name][1]
        results.append({"model": name, "cv_pr_auc": float(cv[name][0]),
                        "pr_auc": float(average_precision_score(y[te], p)),
                        "precision": float(precision_score(y[te], hit, zero_division=0)),
                        "recall": float(recall_score(y[te], hit, zero_division=0)),
                        "threshold": cv[name][1]})
    best = max(cv, key=lambda n: cv[n][0])
    imp = permutation_importance(models[best], X[te], y[te], scoring="average_precision",
                                 n_repeats=5, random_state=1)
    return models[best], best, results, dict(zip(FLOOD_FEATURES, imp.importances_mean.tolist()))

def patterns(df):
    """Unsupervised: weather types (K-means) and unusual days (Isolation Forest)."""
    d = df[WEATHER].dropna()
    Z = StandardScaler().fit_transform(d)
    labels = KMeans(4, n_init=10, random_state=1).fit_predict(Z)
    clusters = [{"days": int((labels == k).sum()), **d[labels == k].mean().round(1).to_dict()} for k in range(4)]
    score = IsolationForest(random_state=1).fit(Z).score_samples(Z)
    odd = d.iloc[np.argsort(score)[:8]]
    return clusters, [{"date": str(i.date()), **r.round(1).to_dict()} for i, r in odd.iterrows()]

def run(df, lat, lon):
    model, best, results, importance = flood(df)
    clusters, anomalies = patterns(df)
    joblib.dump({"model": model, "lat": lat, "lon": lon}, MODEL_PATH)
    report = {"location": [lat, lon], "days": len(df), "best": best, "flood": results,
              "rain": rainfall(df), "importance": importance, "clusters": clusters,
              "anomalies": anomalies,
              "monthly_rain": (df.precipitation_sum.resample("MS").sum()
                               .groupby(lambda t: t.month).mean().round(1).tolist())}
    (ROOT / "report.json").write_text(json.dumps(report), encoding="utf-8")
    print(pd.DataFrame(results).round(3).to_string(index=False))
    print(pd.DataFrame(report["rain"]).round(2).to_string(index=False))
    print("Saved model.joblib and report.json. Open http://127.0.0.1:8000/lab")

if __name__ == "__main__":
    lat, lon = map(float, sys.argv[1:3])
    run(load(lat, lon), lat, lon)
