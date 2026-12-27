"""Multi-objective decision making with explanations."""
import numpy as np

KEYS = ["cost","days","co2","risk"]
NAMES = {"cost":"cost (USD)","days":"worst-case days","co2":"CO2 (t)","risk":"disruption chance"}

def pareto(cands):
    """Keep options that no other option beats or ties on every objective."""
    X = np.array([[c[k] for k in KEYS] for c in cands]).round(6)
    return [c for c, x in zip(cands, X)
            if not np.any(np.all(X <= x, 1) & np.any(X < x, 1))]

def normalise(cands):
    X = np.array([[c[k] for k in KEYS] for c in cands])
    span = np.ptp(X, axis=0)
    return (X - X.min(0)) / np.where(span == 0, 1, span)

def rank(cands, weights):
    """Lower score is better. Returns (ordered candidates, per-criterion penalties)."""
    w = np.array([weights[k] for k in KEYS], float)
    if w.sum() <= 0:
        raise ValueError("Give at least one priority a weight above zero.")
    parts = normalise(cands) * w / w.sum()
    order = np.argsort(parts.sum(1), kind="stable")
    return [cands[i] for i in order], parts[order]

def robustness(cands, winner, n=3000, seed=1):
    """Share of random priority mixes under which the winner still wins."""
    W = np.random.default_rng(seed).dirichlet(np.ones(len(KEYS)), n)
    best = (normalise(cands) @ W.T).argmin(0)
    return float(np.mean(best == cands.index(winner)))

def flips(cands, weights):
    """For each priority, the smallest tested increase that changes the pick."""
    top = rank(cands, weights)[0][0]
    out = []
    for k in KEYS:
        for extra in np.arange(.05, 2.01, .05):
            new = rank(cands, {**weights, k: weights[k] + extra})[0][0]
            if new is not top:
                out.append(f"Raise the {NAMES[k]} weight by {extra:.2f}: switch to {new['route']} at {new['speed']} kn.")
                break
    return out

def explain(best, other):
    lines = []
    for k in KEYS:
        d = best[k] - other[k]
        if abs(d) < 1e-9:
            continue
        amount = f"{abs(d)*100:.0f} points" if k == "risk" else f"{abs(d):,.0f}" if k != "days" else f"{abs(d):.1f}"
        lines.append(f"{'Better' if d < 0 else 'Worse'} on {NAMES[k]} by {amount}")
    return lines

def why_not(best, cands, weights, node):
    """Best-ranked option through a waypoint the pick avoids, or None."""
    via = [c for c in cands if node in c["path"][1:-1]]
    if node in best["path"] or not via:
        return None
    alt = rank(via + [best], weights)[0]
    alt = next(c for c in alt if c is not best)
    return alt, explain(alt, best)
