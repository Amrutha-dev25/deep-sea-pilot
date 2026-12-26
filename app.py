import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pilot.data import NODES
from pilot.risk import read_advisories
from pilot.routing import candidates
from pilot.decide import KEYS, NAMES, pareto, rank, robustness, flips, explain

st.set_page_config(page_title="Deep Sea Pilot", layout="wide")
st.title("Deep Sea Pilot")
st.write("Route decision support for shipping operations. All figures are illustrative.")

with st.sidebar:
    ports = list(NODES)
    origin = st.selectbox("From", ports, ports.index("Mumbai"))
    dest = st.selectbox("To", ports, ports.index("Rotterdam"))
    deadline = st.number_input("Deadline (days)", 1, 120, 40)
    fuel = st.slider("Fuel price (USD per tonne)", 300, 1200, 600)
    carbon = st.slider("Carbon price (USD per tonne CO2)", 0, 250, 80)
    st.subheader("Your priorities")
    weights = {k: st.slider(NAMES[k], 0.0, 1.0, d) for k, d in zip(KEYS, [.4,.25,.15,.2])}

news = st.text_area("Advisories, one per line",
                    "Missile attack on merchant vessel in the Red Sea\nModerate congestion at Singapore anchorage")
probs, findings = read_advisories(news)
if findings:
    st.dataframe(pd.DataFrame(findings), hide_index=True)

if origin == dest:
    st.info("Choose two different ports."); st.stop()
if not sum(weights.values()):
    st.info("Give at least one priority a weight above zero."); st.stop()

every = candidates(origin, dest, probs, fuel_price=fuel, carbon_price=carbon)
ok = [c for c in every if c["days"] <= deadline]
if not ok:
    st.warning("No option meets the deadline, so all options are ranked.")
    ok = every
front = pareto(ok)
ranked, parts = rank(front, weights)
best = ranked[0]

st.header(f"Sail {best['route']} at {best['speed']} knots")
for col, k in zip(st.columns(4), KEYS):
    v = best[k]
    col.metric(NAMES[k], f"{v:.0%}" if k == "risk" else f"{v:.1f}" if k == "days" else f"{v:,.0f}")

fig = go.Figure()
for c, width, colour in [(x, 2, "#9DB4BD") for x in ranked[1:4]] + [(best, 5, "#C2410C")]:
    fig.add_scattergeo(lat=[NODES[n][0] for n in c["path"]], lon=[NODES[n][1] for n in c["path"]],
                       text=c["path"], mode="lines+markers", name=f"{c['route']} ({c['speed']} kn)",
                       line=dict(width=width, color=colour))
fig.update_geos(projection_type="natural earth", showland=True, landcolor="#E8E2CF",
                showocean=True, oceancolor="#CFE3EA")
fig.update_layout(height=450, margin=dict(l=0,r=0,t=0,b=0), legend=dict(orientation="h"))
st.plotly_chart(fig)
st.caption("The map is schematic: lines join waypoints and are not navigable tracks.")

st.subheader("Why this option")
st.write(f"It stays on top in {robustness(front, best):.0%} of randomly drawn priority mixes.")
if len(ranked) > 1:
    st.write(f"Compared with the runner-up, {ranked[1]['route']} at {ranked[1]['speed']} kn:")
    st.markdown("\n".join(f"- {s}" for s in explain(best, ranked[1])))
st.write("Weighted penalty of the top five (shorter is better)")
top = pd.DataFrame(parts[:5], columns=[NAMES[k] for k in KEYS],
                   index=[f"{i+1}. {c['route']} @ {c['speed']}" for i, c in enumerate(ranked[:5])])
st.bar_chart(top, horizontal=True)
changes = flips(front, weights)
st.write("What would change the answer")
st.markdown("\n".join(f"- {s}" for s in changes) or "No tested priority increase changes it.")

with st.expander(f"All {len(front)} efficient options"):
    st.dataframe(pd.DataFrame(ranked)[["route","speed","nm",*KEYS]], hide_index=True)
