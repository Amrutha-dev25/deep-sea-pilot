import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pilot.data import NODES
import searoute
from pilot.risk import read_advisories, evaluate
from pilot.routing import candidates
from pilot.decide import KEYS, NAMES, pareto, rank, robustness, flips, explain, why_not

st.set_page_config(page_title="Deep Sea Pilot", layout="wide")
cached_candidates = st.cache_data(candidates)
cached_eval = st.cache_data(evaluate)

@st.cache_data
def sea_line(a, b):
    """Sea-lane geometry for drawing; falls back to a straight segment."""
    ends = [[NODES[n][1], NODES[n][0]] for n in (a, b)]
    try:
        pts = searoute.searoute(*ends)["geometry"]["coordinates"]
    except Exception:
        pts = ends
    return [p[1] for p in pts], [p[0] for p in pts]
st.title("Deep Sea Pilot")
st.warning("Simulation mode: distances, probabilities and prices are illustrative, not live data.")

with st.sidebar:
    ports = list(NODES)
    origin = st.selectbox("From", ports, ports.index("Mumbai"))
    dest = st.selectbox("To", ports, ports.index("Rotterdam"))
    deadline = st.number_input("Deadline (days)", 1, 120, 40)
    fuel = st.slider("Fuel price (USD per tonne)", 300, 1200, 600)
    carbon = st.slider("Carbon price (USD per tonne CO2)", 0, 250, 80)
    scenario = st.selectbox("What if", ["Nothing extra","Suez closed","Red Sea escalation","Fuel price up 40%"])
    st.subheader("Your priorities")
    weights = {k: st.slider(NAMES[k], 0.0, 1.0, d) for k, d in zip(KEYS, [.4,.25,.15,.2])}

news = st.text_area("Advisories, one per line",
                    "Missile attack on merchant vessel in the Red Sea\nModerate congestion at Singapore anchorage")
probs, findings = read_advisories(news)
if scenario == "Red Sea escalation":
    probs["Bab el-Mandeb"] = .9
if scenario == "Fuel price up 40%":
    fuel *= 1.4
closed = ("Suez",) if scenario == "Suez closed" else ()
if findings:
    st.dataframe(pd.DataFrame(findings), hide_index=True)

if origin == dest:
    st.info("Choose two different ports."); st.stop()
if not sum(weights.values()):
    st.info("Give at least one priority a weight above zero."); st.stop()

every = cached_candidates(origin, dest, probs, fuel_price=fuel, carbon_price=carbon, closed=closed)
if not every:
    st.error("No route exists with that closure."); st.stop()
ok = [c for c in every if c["days"] <= deadline]
late = not ok
if late:
    st.warning("No option meets the deadline, so all options are ranked. The recommendation below is LATE.")
    ok = every
front = pareto(ok)
ranked, parts = rank(front, weights)
best = ranked[0]

st.header(f"Sail {best['route']} at {best['speed']} knots")
for col, k in zip(st.columns(4), KEYS):
    v = best[k]
    col.metric(NAMES[k], f"{v:.0%}" if k == "risk" else f"{v:.1f}" if k == "days" else f"{v:,.0f}")

st.write(f"Voyage days: {best['p10']:.1f} (P10), {best['p50']:.1f} (P50), {best['days']:.1f} (P90). "
         f"Average cost of the worst 5% of voyages: USD {best['cvar95']:,.0f}.")
fig = go.Figure()
for c, width, colour in [(x, 2, "#9DB4BD") for x in ranked[1:4]] + [(best, 5, "#C2410C")]:
    lat, lon = [], []
    for x, y in zip(c["path"], c["path"][1:]):
        la, lo = sea_line(x, y)
        lat += la + [None]; lon += lo + [None]
    fig.add_scattergeo(lat=lat, lon=lon, mode="lines", line=dict(width=width, color=colour),
                       name=f"{c['route']} ({c['speed']} kn)")
fig.add_scattergeo(lat=[NODES[n][0] for n in best["path"]], lon=[NODES[n][1] for n in best["path"]],
                   text=best["path"], mode="markers+text", textposition="top center", showlegend=False)
fig.update_geos(projection_type="natural earth", showland=True, landcolor="#E8E2CF",
                showocean=True, oceancolor="#CFE3EA")
fig.update_layout(height=450, margin=dict(l=0,r=0,t=0,b=0), legend=dict(orientation="h"))
st.plotly_chart(fig)
st.caption("The map is schematic: sea-lane shapes are for display and are not navigational tracks.")

st.subheader("Why this option")
st.write(f"It stays on top in {robustness(front, best):.0%} of randomly drawn priority mixes.")
if len(ranked) > 1:
    st.write(f"Compared with the runner-up, {ranked[1]['route']} at {ranked[1]['speed']} kn:")
    st.markdown("\n".join(f"- {s}" for s in explain(best, ranked[1])))
avoided = [n for n in NODES if n not in best["path"]]
node = st.selectbox("Why not go via", avoided, avoided.index("Suez") if "Suez" in avoided else 0)
answer = why_not(best, every, weights, node)
if answer:
    alt, reasons = answer
    late_note = " It also misses the deadline." if alt["days"] > deadline else ""
    st.write(f"The best option via {node} is {alt['route']} at {alt['speed']} kn.{late_note} Against the pick:")
    st.markdown("\n".join(f"- {r}" for r in reasons))
else:
    st.write(f"No route through {node} is available.")
st.write("Cost against worst-case days, efficient options")
st.scatter_chart(pd.DataFrame(front), x="days", y="cost", size="co2")
st.write("Weighted penalty of the top five (shorter is better)")
top = pd.DataFrame(parts[:5], columns=[NAMES[k] for k in KEYS],
                   index=[f"{i+1}. {c['route']} @ {c['speed']}" for i, c in enumerate(ranked[:5])])
st.bar_chart(top, horizontal=True)
changes = flips(front, weights)
st.write("What would change the answer")
st.markdown("\n".join(f"- {s}" for s in changes) or "No tested priority increase changes it.")

with st.expander(f"All {len(front)} efficient options"):
    st.dataframe(pd.DataFrame(ranked)[["route","speed","nm",*KEYS,"cvar95"]], hide_index=True)

with st.expander("How good is the advisory classifier?"):
    m = cached_eval()
    st.write(f"5-fold cross-validation accuracy {m['cv_accuracy']:.0%}; held-out accuracy "
             f"{m['test_accuracy']:.0%} on {m['test_size']} sentences; severe recall {m['test_severe_recall']:.0%}. "
             "All sentences were written for this demo, so real advisories will likely score worse.")
