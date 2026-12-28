import risk

def test_levels():
    assert [risk.level(s) for s in (0, 25, 50, 75)] == ["low", "moderate", "high", "critical"]

def test_heavy_rain_raises_flood_risk():
    assert risk.flood_rule([60]*37, 30, 20) > 75 > risk.flood_rule([0]*37, 30, 20)

def test_dry_wind_raises_fire_risk():
    assert risk.fire_score(42, 15, 40, 0) > 75 > risk.fire_score(25, 90, 5, 80)
