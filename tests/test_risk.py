import risk

def test_levels():
    assert [risk.level(s) for s in (0, 25, 50, 75)] == ["low", "moderate", "high", "critical"]

def test_rainfall_levels_match_heavy_rain_bands():
    assert [risk.rainfall_level(r) for r in (64.4, 64.5, 115.5, 115.6)] == [
        "low", "high", "high", "critical"]

def test_assessment_classifies_todays_temperature_and_rain(monkeypatch):
    monkeypatch.setattr(risk, "flood_model", lambda *args: None)
    daily = {
        "time": ["2026-01-01"] * 37,
        "precipitation_sum": [70] * 37,
        "temperature_2m_max": [35] * 37,
        "relative_humidity_2m_mean": [50] * 37,
        "wind_speed_10m_max": [10] * 37,
    }

    assessment = risk.assess({"daily": daily, "elevation": 100}, 26.14, 91.74)

    assert assessment["today"]["temperature_level"] == "high"
    assert assessment["today"]["rainfall_level"] == "high"

def test_heavy_rain_raises_flood_risk():
    assert risk.flood_rule([60]*37, 30, 20) > 75 > risk.flood_rule([0]*37, 30, 20)

def test_dry_wind_raises_fire_risk():
    assert risk.fire_score(42, 15, 40, 0) > 75 > risk.fire_score(25, 90, 5, 80)
