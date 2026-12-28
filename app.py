"""API, alert loop and web server. Run: uvicorn app:app"""
import asyncio, logging, os, sqlite3, time
from contextlib import asynccontextmanager
from pathlib import Path
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
import chat, risk
from pydantic import BaseModel, Field

load_dotenv()
ROOT = Path(__file__).parent
DB = ROOT / "alerts.db"
log = logging.getLogger("uvicorn.error")
LAT = Query(..., ge=-85, le=85)
LON = Query(..., ge=-175, le=175)

def db():
    c = sqlite3.connect(DB)
    c.execute("CREATE TABLE IF NOT EXISTS alerts(ts REAL, place TEXT, hazard TEXT, level TEXT, score INT)")
    return c

def watched():
    """WATCH="Name:lat:lon;Name:lat:lon" """
    raw = os.getenv("WATCH", "Guwahati:26.14:91.74")
    return [(n, float(a), float(b)) for n, a, b in (p.split(":") for p in raw.split(";"))]

async def notify(text):
    log.high(text)
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if token and chat:
        async with httpx.AsyncClient(timeout=20) as c:
            r = await c.post(f"https://api.telegram.org/bot{token}/sendMessage",
                             json={"chat_id": chat, "text": text})
            if r.is_error: log.error("Telegram failed: HTTP %s", r.status_code)

async def check_alerts():
    places = watched()
    data = await risk.fetch([(a, b) for _, a, b in places])
    for (name, a, b), d in zip(places, data):
        res = risk.assess(d, a, b)
        for hazard in ("flood", "fire", "heavy rain"):
            if hazard == "heavy rain":
                score = round(res["today"]["rain"])
                lvl = risk.rainfall_level(score)
            else:
                lvl, score = res[f"{hazard}_level"], res[hazard]
            if lvl not in ("high", "critical"): continue
            con = db()
            seen = con.execute("SELECT 1 FROM alerts WHERE place=? AND hazard=? AND level=? AND ts>?",
                               (name, hazard, lvl, time.time()-21600)).fetchone()
            if not seen:
                with con: con.execute("INSERT INTO alerts VALUES(?,?,?,?,?)", (time.time(), name, hazard, lvl, score))
                await notify(f"{lvl.upper()}: {hazard} alert (value {score}) at {name}. Experimental; check official warnings.")
            con.close()

async def loop():
    while True:
        try:
            await check_alerts()
        except Exception as e: log.error("Alert check failed: %s", type(e).__name__)
        await asyncio.sleep(1800)

@asynccontextmanager
async def lifespan(_):
    task = asyncio.create_task(loop())
    yield
    task.cancel()

app = FastAPI(title="DisasterWatch", lifespan=lifespan)

@app.get("/")
def home(): return FileResponse(ROOT / "static/index.html")

@app.get("/lab")
def lab(): return FileResponse(ROOT / "static/lab.html")

@app.get("/api/report")
def report():
    f = ROOT / "report.json"
    if not f.exists(): raise HTTPException(404, "No results yet. Run: python pipeline.py 26.14 91.74")
    return FileResponse(f)

@app.get("/api/risk")
async def get_risk(lat: float = LAT, lon: float = LON):
    try: return risk.assess((await risk.fetch([(lat, lon)]))[0], lat, lon)
    except httpx.HTTPError: raise HTTPException(502, "Weather service unavailable. Try again shortly.")

@app.get("/api/heatmap")
async def heatmap(lat: float = LAT, lon: float = LON):
    pts = [(lat+y*0.25, lon+x*0.25) for y in range(-2, 3) for x in range(-2, 3)]
    try: data = await risk.fetch(pts)
    except httpx.HTTPError: raise HTTPException(502, "Weather service unavailable. Try again shortly.")
    result = []
    for (a, b), d in zip(pts, data):
        assessment = risk.assess(d, a, b)
        result.append({
            **{k: v for k, v in assessment.items() if k in ("lat", "lon", "flood", "fire", "elevation")},
            "temperature": assessment["today"]["temp"],
            "rainfall": assessment["today"]["rain"],
            "temperature_level": assessment["today"]["temperature_level"],
            "rainfall_level": assessment["today"]["rainfall_level"],
        })
    return result

@app.get("/api/fires")
async def fires(lat: float = LAT, lon: float = LON):
    try: return await risk.hotspots(lat, lon)
    except httpx.HTTPError: raise HTTPException(502, "NASA FIRMS unavailable.")

@app.get("/api/alerts")
def alerts():
    con = db()
    rows = con.execute("SELECT ts,place,hazard,level,score FROM alerts ORDER BY ts DESC LIMIT 10").fetchall()
    con.close()
    return [dict(zip(("ts", "place", "hazard", "level", "score"), r)) for r in rows]

class Message(BaseModel):
    text: str = Field(..., min_length=1, max_length=300)
    lat: float = Field(..., ge=-85, le=85)
    lon: float = Field(..., ge=-175, le=175)

@app.post("/api/chat")
async def chatbot(m: Message):
    kind = chat.intent(m.text)
    data = await get_risk(m.lat, m.lon) if kind in ("flood", "fire", "rain", "weather") else None
    return {"intent": kind, "reply": chat.reply(kind, data)}

@app.get("/api/search")
async def search(q: str = Query(..., min_length=2, max_length=80)):
    async with httpx.AsyncClient(timeout=20) as c:
        r = await c.get("https://geocoding-api.open-meteo.com/v1/search", params={"name": q, "count": 5})
    return [{"name": ", ".join(filter(None, (x.get("name"), x.get("admin1"), x.get("country")))),
             "lat": x["latitude"], "lon": x["longitude"]} for x in r.json().get("results", [])]
