"""Qualitative risk (text classifier) and quantitative risk (Monte Carlo)."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from .data import NODES

TRAIN = {
 "calm": ["normal operations resumed","traffic flowing smoothly","no incidents reported",
  "weather is clear and calm","port running on schedule","restrictions lifted","situation stable and safe","queues are minimal"],
 "elevated": ["moderate congestion at anchorage","longer waiting times expected","rough seas forecast",
  "labour talks may slow port work","draft restrictions due to low water","vessels advised to stay alert",
  "heightened tension in the area","some delays reported"],
 "severe": ["missile attack on merchant vessel","canal blocked by grounded ship","cyclone forces port closure",
  "armed boarding and piracy incident","drone strikes on tankers","strike halts all operations",
  "transit suspended until further notice","vessel seized by armed forces"],
}
MULTIPLIER = {"calm": .6, "elevated": 1.6, "severe": 3.0}
ALIASES = {"red sea":"Bab el-Mandeb","bab":"Bab el-Mandeb","malacca":"Singapore","hormuz":"Dubai",
           "good hope":"Cape Town", **{n.lower(): n for n in NODES}}

_model = make_pipeline(TfidfVectorizer(ngram_range=(1,2)), LogisticRegression(C=10))
_model.fit([t for v in TRAIN.values() for t in v], [k for k, v in TRAIN.items() for _ in v])

def read_advisories(text):
    """One advisory per line. Returns (node probabilities, what was understood)."""
    probs = {n: v[2] for n, v in NODES.items()}
    findings = []
    for line in filter(str.strip, text.splitlines()):
        places = sorted({n for a, n in ALIASES.items() if a in line.lower()})
        p = _model.predict_proba([line])[0]
        label = str(_model.classes_[p.argmax()])
        findings.append({"advisory": line.strip(), "places": ", ".join(places) or "none found",
                         "severity": label, "confidence": round(float(p.max()), 2)})
        for n in places:
            probs[n] = min(.95, probs[n] * MULTIPLIER[label])
    return probs, findings

def simulate(path, sailing_days, probs, runs=4000, seed=7):
    """Returns (90th percentile voyage days, probability of any disruption)."""
    rng = np.random.default_rng(seed)
    total = sailing_days * rng.lognormal(0, .05, runs)
    hit_any = np.zeros(runs, bool)
    for node in path[1:]:
        hit = rng.random(runs) < probs[node]
        total += hit * rng.exponential(NODES[node][3], runs)
        hit_any |= hit
    return float(np.percentile(total, 90)), float(hit_any.mean())
