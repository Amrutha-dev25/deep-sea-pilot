"""Candidate generation: graph search over routes, combined with speed choices."""
from itertools import islice
import networkx as nx
import numpy as np
from .data import NODES, EDGES, CHOKEPOINTS
from .risk import simulate

G = nx.Graph()
G.add_weighted_edges_from(EDGES, weight="nm")

def find_paths(origin, dest, k=4, closed=()):
    """k shortest paths, plus the best path that avoids each chokepoint."""
    if origin == dest:
        raise ValueError("Origin and destination must differ.")
    base = G.copy()
    base.remove_nodes_from(set(closed) - {origin, dest})
    if not nx.has_path(base, origin, dest):
        return []
    paths = list(islice(nx.shortest_simple_paths(base, origin, dest, "nm"), k))
    for c in CHOKEPOINTS:
        if c in (origin, dest) or c not in base:
            continue
        H = base.copy(); H.remove_node(c)
        if nx.has_path(H, origin, dest):
            paths.append(nx.shortest_path(H, origin, dest, "nm"))
    return [list(p) for p in dict.fromkeys(map(tuple, paths))]

def candidates(origin, dest, probs, speeds=(12,14,16,18), fuel_price=600,
               day_rate=25000, carbon_price=80, burn_at_14=45, idle_burn=3, closed=()):
    """Cost, time and CO2 are all computed inside the same simulated voyages."""
    out = []
    for path in find_paths(origin, dest, closed=closed):
        nm = nx.path_weight(G, path, "nm")
        tolls = sum(NODES[n][4] for n in path[1:-1])
        war = 300000 * probs["Bab el-Mandeb"] if "Bab el-Mandeb" in path else 0
        for v in speeds:
            sail, wait = simulate(path, nm / (v * 24), probs)
            total = sail + wait
            fuel = sail * burn_at_14 * (v / 14) ** 3 + wait * idle_burn
            co2 = fuel * 3.114
            cost = fuel*fuel_price + total*day_rate + co2*carbon_price + war + tolls
            p10, p50, p90 = np.percentile(total, [10, 50, 90])
            out.append({"path": path, "route": " > ".join(path), "speed": v, "nm": nm,
                        "cost": float(cost.mean()),
                        "cvar95": float(cost[cost >= np.percentile(cost, 95)].mean()),
                        "p10": float(p10), "p50": float(p50), "days": float(p90),
                        "co2": float(co2.mean()), "risk": float((wait > 0).mean())})
    return out
