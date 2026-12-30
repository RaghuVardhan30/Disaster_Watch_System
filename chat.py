"""Intent-classification chatbot: TF-IDF + logistic regression. Answers come from app data."""
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

EXAMPLES = {
 "flood": ["what is the flood risk", "will it flood", "is there a flood danger", "river flooding chance", "am i safe from floods"],
 "fire": ["what is the wildfire risk", "is there a fire danger", "forest fire chance", "will there be a bushfire"],
 "rain": ["will it rain", "rainfall forecast", "how much rain this week", "is it going to rain tomorrow"],
 "weather": ["what is the weather", "temperature today", "how windy is it", "humidity now"],
 "safety": ["what should i do in a flood", "safety tips", "how to prepare for a disaster", "emergency advice"],
 "model": ["which model do you use", "how accurate is the prediction", "model performance", "how does this work"],
 "hello": ["hello", "hi", "hey there", "what can you do", "help"],
}
texts = [t for v in EXAMPLES.values() for t in v]
labels = [k for k, v in EXAMPLES.items() for _ in v]
clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)),
                    LogisticRegression(C=20, max_iter=1000)).fit(texts, labels)
HELP = "Ask me about flood risk, fire risk, rainfall, today's weather, safety tips or the model."

def intent(message):
    if not set(clf[0].build_analyzer()(message)) & set(clf[0].vocabulary_): return "unknown"
    p = clf.predict_proba([message])[0]
    return clf.classes_[p.argmax()] if p.max() >= 0.3 else "unknown"

def reply(kind, r):
    """r is the risk result for the selected place (None if not needed)."""
    if kind in ("flood", "fire"):
        return f"{kind.title()} risk here is {r[kind]}/100 ({r[kind+'_level']}). This is experimental, so check official warnings."
    if kind == "rain":
        days = ", ".join(f"{d['date'][5:]}: {d['probability']}% rain chance" if d["probability"] is not None
                         else f"{d['date'][5:]}: rain chance unavailable" for d in r["forecast"])
        return f"Rainfall prediction (month-day) from Open-Meteo best-match forecast: {days}."
    if kind == "weather":
        t = r["today"]
        return f"Today: {t['temp']} °C, {t['humidity']}% humidity, {t['rain']} mm rain, wind {t['wind']} km/h."
    if kind == "safety":
        return ("For floods: move to higher ground, never walk or drive through floodwater, switch off power if safe. "
                "For fires: leave early and avoid smoke. In India, call 112 in an emergency.")
    if kind == "model":
        f = Path(__file__).parent / "report.json"
        if not f.exists(): return "No trained results yet. Run pipeline.py first."
        d = json.loads(f.read_text(encoding="utf-8"))
        best = next(x for x in d["flood"] if x["model"] == d["best"])
        return (f"Best flood model: {d['best']}. On 2020-2025 test data: PR-AUC {best['pr_auc']:.2f}, "
                f"precision {best['precision']:.2f}, recall {best['recall']:.2f}.")
    return HELP
