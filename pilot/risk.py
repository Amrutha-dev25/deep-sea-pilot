"""Advisory classification and joint delay simulation."""
import csv, re
from functools import lru_cache
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from .data import NODES

MULTIPLIER = {"calm": .6, "elevated": 1.6, "severe": 3.0}
ALIASES = {"red sea": "Bab el-Mandeb", "bab el-mandeb": "Bab el-Mandeb", "bab": "Bab el-Mandeb",
           "malacca": "Singapore", "hormuz": "Dubai", "good hope": "Cape Town",
           **{n.lower(): n for n in NODES}}
NEGATED = re.compile(r"\b(no|not|without)\s+(\w+\s+){0,2}?"
                     r"(attacks?|incidents?|piracy|strikes?|closures?|delays?|disruptions?)\b")
REVIEW_BELOW = .55

def load(split):
    with open(Path(__file__).parents[1] / "data" / "advisories.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    return [r["text"] for r in rows], [r["label"] for r in rows]

def pipeline():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                         LogisticRegression(C=5, max_iter=1000))

@lru_cache(maxsize=1)
def model():
    return pipeline().fit(*load("train"))

def evaluate():
    X, y = load("train")
    cv = cross_val_predict(pipeline(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    tx, ty = load("test")
    pred = model().predict(tx)
    severe = [p == "severe" for p, t in zip(pred, ty) if t == "severe"]
    return {"cv_accuracy": float(np.mean(cv == np.array(y))),
            "test_accuracy": float(np.mean(pred == np.array(ty))),
            "test_severe_recall": float(np.mean(severe)), "test_size": len(ty)}

def find_places(line):
    low = line.lower()
    return sorted({n for a, n in ALIASES.items() if re.search(rf"\b{re.escape(a)}\b", low)})

def classify(line):
    """Returns (label, confidence, note)."""
    p = model().predict_proba([line])[0]
    label, conf = str(model().classes_[p.argmax()]), float(p.max())
    if NEGATED.search(line.lower()):
        return "calm", conf, "negation rule, please check"
    return label, conf, "low confidence, please check" if conf < REVIEW_BELOW else ""

def read_advisories(text):
    """Each place takes its most severe advisory once, so repeats never compound."""
    worst, findings = {}, []
    for line in filter(str.strip, text.splitlines()):
        places = find_places(line)
        label, conf, note = classify(line)
        findings.append({"advisory": line.strip(), "places": ", ".join(places) or "none found",
                         "severity": label, "confidence": round(conf, 2), "note": note})
        for n in places:
            worst[n] = max(worst.get(n, 0), MULTIPLIER[label])
    probs = {n: min(.95, v[2] * worst.get(n, 1)) for n, v in NODES.items()}
    return probs, findings

def simulate(path, sailing_days, probs, runs=4000, seed=7):
    """Per-run (sailing days, waiting days). Each node has its own random stream,
    so every option faces the same simulated events."""
    sail = sailing_days * np.random.default_rng(seed).lognormal(0, .05, runs)
    wait = np.zeros(runs)
    for node in path:
        rng = np.random.default_rng([seed, list(NODES).index(node)])
        wait += (rng.random(runs) < probs[node]) * rng.exponential(NODES[node][3], runs)
    return sail, wait
