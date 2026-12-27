from pilot.risk import read_advisories, find_places, classify
from pilot.routing import candidates, find_paths
from pilot.decide import pareto, rank, why_not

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

def test_repeats_do_not_compound():
    one = read_advisories("Missile attack in the Red Sea")[0]
    two = read_advisories("Missile attack in the Red Sea\nMissile attack in the Red Sea")[0]
    assert one == two

def test_alias_needs_whole_word():
    assert find_places("probably fine at alibaba") == []

def test_negation():
    assert classify("no missile attack reported")[0] == "calm"

def test_closure_removes_waypoint():
    assert all("Suez" not in p for p in find_paths("Mumbai","Rotterdam", closed=("Suez",)))

def test_percentiles_ordered_and_seeded():
    probs = read_advisories("")[0]
    a, b = (candidates("Mumbai","Rotterdam", probs) for _ in range(2))
    assert a == b and all(c["p10"] <= c["p50"] <= c["days"] and c["cvar95"] >= c["cost"] for c in a)

def test_why_not_avoided_waypoint():
    cands = candidates("Mumbai","Rotterdam", read_advisories("")[0])
    best = next(c for c in cands if "Suez" not in c["path"])
    assert "Suez" in why_not(best, cands, W, "Suez")[0]["path"]
