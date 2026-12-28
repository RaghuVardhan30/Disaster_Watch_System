import asyncio

import app


def test_station_endpoints_are_removed():
    paths = {route.path for route in app.app.routes}

    assert not any(path.startswith("/api/stations") for path in paths)


def test_heatmap_includes_weather_values(monkeypatch):
    async def fetch(points):
        return [{} for _ in points]

    def assess(_, lat, lon):
        return {
            "lat": lat, "lon": lon, "flood": 10, "fire": 20, "elevation": 30,
            "today": {
                "temp": 35, "rain": 70,
                "temperature_level": "high", "rainfall_level": "high",
            },
        }

    monkeypatch.setattr(app.risk, "fetch", fetch)
    monkeypatch.setattr(app.risk, "assess", assess)

    grid = asyncio.run(app.heatmap(26.14, 91.74))

    assert len(grid) == 25
    assert grid[0]["temperature"] == 35
    assert grid[0]["rainfall"] == 70
    assert grid[0]["temperature_level"] == "high"
    assert grid[0]["rainfall_level"] == "high"
