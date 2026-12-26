"""Candidate generation: graph search over routes, combined with speed choices."""
from itertools import islice
import networkx as nx
from .data import NODES, EDGES, CHOKEPOINTS
from .risk import simulate

G = nx.Graph()
G.add_weighted_edges_from(EDGES, weight="nm")

def find_paths(origin, dest, k=4):
    """k shortest paths, plus the best path that avoids each chokepoint."""
    if origin == dest:
        raise ValueError("Origin and destination must differ.")
    paths = list(islice(nx.shortest_simple_paths(G, origin, dest, "nm"), k))
    for c in CHOKEPOINTS:
        if c in (origin, dest):
            continue
        H = G.copy(); H.remove_node(c)
        if nx.has_path(H, origin, dest):
            paths.append(nx.shortest_path(H, origin, dest, "nm"))
    return [list(p) for p in dict.fromkeys(map(tuple, paths))]

def candidates(origin, dest, probs, speeds=(12,14,16,18), fuel_price=600,
               day_rate=25000, carbon_price=80, burn_at_14=45):
    out = []
    for path in find_paths(origin, dest):
        nm = nx.path_weight(G, path, "nm")
        for v in speeds:
            days = nm / (v * 24)
            fuel = burn_at_14 * (v / 14) ** 3 * days          # cube law
            co2 = fuel * 3.114
            p90, risk = simulate(path, days, probs)
            war = 300000 * probs["Bab el-Mandeb"] if "Bab el-Mandeb" in path else 0
            cost = (fuel*fuel_price + p90*day_rate + co2*carbon_price + war
                    + sum(NODES[n][4] for n in path[1:-1]))
            out.append({"path": path, "route": " > ".join(path), "speed": v, "nm": nm,
                        "cost": cost, "days": p90, "co2": co2, "risk": risk})
    return out
