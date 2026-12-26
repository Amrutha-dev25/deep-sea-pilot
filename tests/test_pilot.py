from pilot.risk import read_advisories
from pilot.routing import candidates, find_paths
from pilot.decide import pareto, rank

W = {"cost":1,"days":1,"co2":1,"risk":1}

def test_alternative_avoids_suez():
    assert any("Suez" not in p for p in find_paths("Mumbai","Rotterdam"))

def test_severe_advisory_raises_risk():
    base = read_advisories("")[0]["Bab el-Mandeb"]
    new = read_advisories("Missile attack on merchant vessel in the Red Sea")[0]["Bab el-Mandeb"]
    assert new > base

def test_pipeline_ranks_efficient_options():
    front = pareto(candidates("Mumbai","Rotterdam", read_advisories("")[0]))
    ranked, parts = rank(front, W)
    assert ranked and list(parts.sum(1)) == sorted(parts.sum(1))
