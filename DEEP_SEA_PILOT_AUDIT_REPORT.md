# Deep Sea Pilot — Comprehensive Engineering & AI/ML Audit Report

**Audit Date:** December 26, 2026  
**Repository:** `d:\deep-sea-pilot`  
**Audit Scope:** Complete codebase inspection, AI/ML maturity, optimization algorithms, data integration, system architecture, production readiness, UX, and technical interview readiness.  
**Status:** Analysis-only phase (no source files modified).

---

## 1. Executive Summary

**Deep Sea Pilot** is a compact (~230 lines of Python across `app.py` and `pilot/`) maritime route decision-support prototype built with Streamlit, NetworkX, Scikit-learn, NumPy, Pandas, and Plotly.

### Overall Verdict
As a **proof-of-concept / academic demo**, the project is clean, readable, and implements an end-to-end decision-support loop: qualitative text -> risk adjustment -> graph routing -> Monte Carlo simulation -> Pareto filtering -> weighted ranking -> sensitivity/explainability.

However, as an **industry-grade AI/ML or Software Engineering portfolio project**, it is currently **too small, uncalibrated, and fragile** to withstand scrutiny in senior/applied-AI interviews:
- **ML/NLP is a toy demonstration:** The classifier trains at import time on **24 hardcoded sentences** (8 per class) with no train/test split, no cross-validation, no calibration, and no negation handling.
- **Several subtle domain & mathematical bugs exist:**
  - `candidates()` in `pilot/routing.py` charges **fuel and CO₂ based on deterministic `days` (`nm / (v * 24)`)**, while charging **time-charter cost based on `p90` (90th percentile Monte Carlo days)**, mixing expected and tail-risk quantities inconsistently.
  - `read_advisories()` in `pilot/risk.py` multiplies node disruption probabilities **in-place across multiple lines** (`probs[n] = min(.95, probs[n] * MULTIPLIER[label])`), making the result order-dependent and allowing two "calm" advisories to artificially suppress risk or two "elevated" advisories to compound multiplicatively without bound (up to 0.95).
  - `pareto()` in `pilot/decide.py` compares floating-point objectives without tolerance, and `flips()` mutates a single weight upward by `0.05..2.00` without re-normalizing, which is hard to interpret.
  - `pytest` is listed in `requirements.txt` (`pytest>=8`) but is **not installed in `.venv`**, so tests cannot run out of the box in the current environment.
- **Zero production engineering:** No type hints, no logging, no caching (`@st.cache_data` / `@st.cache_resource`), no input validation/error handling for disconnected or invalid graphs, no CI/CD, and no data/model versioning.

---

## 2. Existing Architecture Diagram

```mermaid
flowchart TD
    UI["app.py (Streamlit UI)"] -->|"User Inputs: Origin, Dest, Deadline, Fuel, Carbon, Weights"| UI
    UI -->|"Raw Advisory Text"| Risk["pilot/risk.py: read_advisories()"]
    
    subgraph ML_Pipeline ["Import-Time ML (pilot/risk.py)"]
        TrainData["TRAIN (24 hardcoded sentences)"] --> Tfidf["TfidfVectorizer(ngram_range=(1,2))"]
        Tfidf --> LogReg["LogisticRegression(C=10)"]
    end
    
    LogReg --> Risk
    Data["pilot/data.py: NODES, EDGES, CHOKEPOINTS"] --> Risk
    Data --> Routing["pilot/routing.py: G, find_paths(), candidates()"]
    
    Risk -->|"probs (dict), findings (list)"| Routing
    Routing -->|"calls simulate() 4000 runs per route-speed"| Sim["pilot/risk.py: simulate()"]
    Sim -->|"p90 days, disruption risk"| Routing
    
    Routing -->|"every (list of candidate dicts)"| Filter["app.py: Deadline Filter"]
    Filter -->|"ok (filtered candidates)"| Decide["pilot/decide.py: pareto(), rank(), robustness(), flips(), explain()"]
    Decide -->|"best, ranked, parts, explanations"| UI
    UI -->|"Plotly Scattergeo + Bar Chart + Dataframe"| User["Shipping Operations Manager"]
```

---

## 3. Complete Module-by-Module Audit

### 3.1 `pilot/data.py` (20 lines)
- **Responsibility:** Stores static, hand-entered maritime network topology (`NODES`, `EDGES`, `CHOKEPOINTS`).
- **Inputs/Outputs:** No functions; exports 3 module-level constants.
- **Dependencies:** None.
- **Implementation Quality:** Minimalist. Uses raw tuples `(lat, lon, disruption_prob, mean_delay_days, toll_usd)` instead of dataclasses or typed schemas, making indexing (`NODES[node][3]`, `NODES[n][4]`) error-prone and unreadable.
- **Limitations:** Only 13 nodes and 21 undirected edges. Distances are approximate nautical miles. No canal beam/draft constraints, no seasonal/weather attributes, no port congestion baselines.

### 3.2 `pilot/risk.py` (48 lines)
- **Responsibility:**
  1. Qualitative risk classification of text advisories (`read_advisories`).
  2. Quantitative voyage delay & disruption simulation (`simulate`).
- **Inputs/Outputs:**
  - `read_advisories(text: str)` -> `(probs: dict[str, float], findings: list[dict])`
  - `simulate(path, sailing_days, probs, runs=4000, seed=7)` -> `(p90_days: float, disruption_prob: float)`
- **Dependencies:** `numpy`, `scikit-learn` (`TfidfVectorizer`, `LogisticRegression`, `make_pipeline`), `pilot.data.NODES`.
- **Algorithm:**
  - Fits a TF-IDF (1–2 n-grams) + Logistic Regression (`C=10`) pipeline at module import time on 24 sentences.
  - Matches place names via substring check (`a in line.lower()`) against `ALIASES`.
  - Multiplies baseline `NODES[n][2]` by `0.6` (calm), `1.6` (elevated), or `3.0` (severe), capped at `0.95`.
  - Monte Carlo: `total = sailing_days * lognormal(0, 0.05)` + sum over `path[1:]` of `Bernoulli(probs[node]) * Exponential(mean_delay_days)`.
- **Limitations & Bugs:**
  - **Import-time training:** Model retrains every time `pilot.risk` is imported.
  - **Substring matching bug:** `a in line.lower()` can false-match substrings (e.g., `"bab"` in `"probably"`).
  - **Compound probability mutation:** Multiple advisories for the same node multiply `probs[n]` sequentially.
  - **Origin excluded in `simulate`:** Loops over `path[1:]`, ignoring disruption at the origin port.

### 3.3 `pilot/routing.py` (38 lines)
- **Responsibility:** Generates candidate `(route, speed)` combinations and computes voyage costs.
- **Inputs/Outputs:**
  - `find_paths(origin, dest, k=4)` -> `list[list[str]]`
  - `candidates(origin, dest, probs, speeds=(12,14,16,18), ...)` -> `list[dict]`
- **Dependencies:** `itertools.islice`, `networkx`, `pilot.data`, `pilot.risk.simulate`.
- **Algorithm:**
  - Builds an undirected `nx.Graph` `G` weighted by `nm`.
  - Finds `k=4` shortest simple paths (`nx.shortest_simple_paths`), then for each chokepoint not equal to `origin`/`dest`, removes the node and finds 1 shortest path. Deduplicates paths.
  - Evaluates 4 speeds `(12, 14, 16, 18)` knots per path using the Admiralty cube law (`burn_at_14 * (v / 14)**3 * days`), `3.114` tonnes CO₂ per tonne fuel, `simulate()` for `p90` and `risk`, and a hardcoded war-risk premium (`300000 * probs["Bab el-Mandeb"]`).
- **Limitations & Bugs:**
  - **Cost inconsistency:** Fuel and CO₂ use deterministic `days`, while charter cost uses `p90`.
  - **Hardcoded war-risk:** Only applies to `"Bab el-Mandeb"`.
  - **Tolls:** `sum(NODES[n][4] for n in path[1:-1])` excludes origin/dest tolls (acceptable for canal tolls like Suez/Panama, but undocumented).
  - **No graph connectivity guard:** `nx.shortest_simple_paths` raises `NetworkXNoPath` if disconnected (currently all 13 nodes are connected, but fragile).

### 3.4 `pilot/decide.py` (53 lines)
- **Responsibility:** Multi-objective Pareto filtering, normalization, weighted ranking, robustness testing, weight-flip sensitivity, and pairwise explanation.
- **Inputs/Outputs:** `pareto(cands)`, `normalise(cands)`, `rank(cands, weights)`, `robustness(cands, winner, n=3000, seed=1)`, `flips(cands, weights)`, `explain(best, other)`.
- **Dependencies:** `numpy`.
- **Algorithm:**
  - `pareto`: $O(N^2)$ dominance check across `["cost", "days", "co2", "risk"]`.
  - `normalise`: Min-max scaling per objective.
  - `rank`: Weighted sum of normalized objectives (lower is better).
  - `robustness`: Samples 3,000 Dirichlet(1,1,1,1) weight vectors and computes win rate of `winner`.
  - `flips`: Increments each weight by `0.05..2.00` to find when the top pick changes.
- **Limitations & Bugs:**
  - **Rank reversal:** Min-max normalization depends on the candidate set `cands`; adding/removing a dominated or extreme option shifts all scores.
  - **`cands.index(winner)` in `robustness`:** Relies on dict equality/identity; fragile if dicts are copied.

### 3.5 `app.py` (73 lines)
- **Responsibility:** Streamlit dashboard, user inputs, orchestration, Plotly map, and explanation rendering.
- **Limitations:**
  - Recomputes everything on every widget interaction (no `@st.cache_data`).
  - No separation of concerns (business logic like deadline filtering lives in `app.py`).
  - Map (`go.Figure` + `add_scattergeo`) draws straight lines across continents.

### 3.6 `tests/test_pilot.py` (18 lines)
- **Responsibility:** 3 basic smoke tests (`test_alternative_avoids_suez`, `test_severe_advisory_raises_risk`, `test_pipeline_ranks_efficient_options`).
- **Status:** `pytest` is **not installed** in `.venv` (`No module named pytest`), so tests were not executable in the current environment.
- **Coverage:** Extremely thin; does not test `simulate()`, `robustness()`, `flips()`, `explain()`, edge cases, or ML metrics.

---

## 4. Current Functionality vs. Actual Implementation

| Advertised Feature | Status | Reality in Code |
| :--- | :--- | :--- |
| Maritime advisory classification (calm, elevated, severe) | **Partially Implemented (Toy)** | Trained on 24 hardcoded sentences at import time. No evaluation metrics. |
| Place-name matching & risk probability adjustments | **Implemented (Fragile)** | Substring matching (`a in line.lower()`) with false-positive risk (e.g., `"bab"`). Order-dependent multiplication. |
| Maritime graph-based route finding | **Implemented** | 13-node, 21-edge static undirected graph in NetworkX. |
| 4 shortest simple paths + chokepoint avoidance | **Implemented** | `islice(nx.shortest_simple_paths, 4)` + 1 shortest path per removed chokepoint. |
| 4 vessel speeds per route | **Implemented** | Hardcoded `(12, 14, 16, 18)` knots, single vessel profile (`burn_at_14=45`). |
| Fuel, charter, carbon, toll, war-risk costs | **Implemented (Buggy)** | Fuel/CO₂ use deterministic `days`; charter uses `p90`. War-risk hardcoded to Bab el-Mandeb. |
| Monte Carlo voyage simulation (4,000 runs) | **Implemented** | Vectorized NumPy simulation (`lognormal` + `bernoulli * exponential`). |
| Deadline filtering & Pareto-front optimization | **Implemented** | Filters `days <= deadline` (falls back to all if none), then $O(N^2)$ Pareto check. |
| Weighted multi-objective route ranking | **Implemented** | Min-max normalization + weighted sum. |
| Trade-off explanations, robustness & sensitivity | **Implemented** | Pairwise diff, 3,000 Dirichlet samples, and 0.05-step weight perturbation. |

---

## 5. Critical Bugs & Technical Weaknesses

1. **Substring Alias Collision (`pilot/risk.py:21, 31`):** `"bab"` matches `"probably"`, `"alibaba"`, etc. Must use word-boundary regex (`\b...\b`) or NER.
2. **Inconsistent Cost Horizon (`pilot/routing.py:28-33`):** Fuel and CO₂ are computed on deterministic `days`, whereas charter cost (`p90 * day_rate`) uses the 90th percentile. Either use expected days for all or simulate cost inside Monte Carlo and take `E[cost]` / `CVaR[cost]`.
3. **Multiplicative Risk Compounding (`pilot/risk.py:36`):** Feeding two "calm" advisories for the same port multiplies risk by `0.6 * 0.6 = 0.36`. Feeding two "elevated" advisories multiplies by `1.6 * 1.6 = 2.56`.
4. **Missing `pytest` in `.venv`:** `requirements.txt` lists `pytest>=8`, but `.venv` lacks it.
5. **No Caching in Streamlit (`app.py`):** Every slider move re-runs 4,000 Monte Carlo simulations per candidate and 3,000 Dirichlet draws.
6. **Silent Fallback on Empty Deadline (`app.py:36-38`):** Warns the user, which is good, but then ranks infeasible routes without flagging them in the final table.

---

## 6. AI/ML Maturity Assessment

### 6.1 Current NLP Risk Classifier
- **Dataset:** 24 sentences total (8 calm, 8 elevated, 8 severe). Zero real-world maritime advisories.
- **Model:** `TfidfVectorizer(ngram_range=(1,2))` + `LogisticRegression(C=10)`. `C=10` is high (weak regularization), encouraging memorization of the 24 phrases.
- **Evaluation:** **None.** No train/test split, no k-fold CV, no precision/recall/F1, no confusion matrix, no calibration curve (Brier score / ECE).
- **Negation & Generalization:** Fails on negation (e.g., *"no missile attack reported"* triggers `"missile attack"` -> `severe`).
- **Verdict:** **Demonstration only.** Not usable for real-world decision support.

### 6.2 Realistic Improvement Path (NLP)
1. **Dataset:** Curate 500–2,000 labelled maritime advisories from UKMTO, MARAD, and IMO/USCG notices, with multi-label or ordinal severity + location annotations.
2. **Baseline:** Stratified 5-fold CV with TF-IDF + calibrated Logistic Regression / LinearSVC (`CalibratedClassifierCV`), evaluated on Macro-F1, per-class Recall (critical for `severe`), and Expected Calibration Error (ECE).
3. **Transformer Upgrade (Where Justified):** Fine-tune **DeBERTa-v3-small** or **RoBERTa-base** (or zero-shot/few-shot with a compact NLI model) specifically to handle negation, context, and unseen phrasing.
4. **NER & Location Resolution:** Replace substring matching with spaCy NER (`GPE`/`LOC`) + maritime gazetteer fuzzy matching (e.g., RapidFuzz against UN/LOCODE + chokepoint polygons).
5. **Human-in-the-Loop:** Flag predictions with max probability `< 0.65` or high entropy for operator review.

### 6.3 Predictive Modelling Opportunities

| Model | Target | Required Dataset | Key Features | Candidate Algorithms | Metrics & Validation | Leakage Risk | Achievable? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Voyage ETA / Delay** | Actual arrival delay (hours) | Historical AIS + port call logs | Distance, vessel speed, season, port congestion index, weather | LightGBM / XGBoost + Quantile Regression | MAE, RMSE, Pinball loss (P90); Time-based split | Using post-departure speed/AIS | **Yes** (with public AIS/port datasets) |
| **Disruption Probability** | $P(\text{delay} > 24\text{h})$ | Historical incidents + advisories + weather | Advisory severity, wave height, wind speed, chokepoint traffic | Calibrated GBDT / Logistic Regression | PR-AUC, Brier Score; Temporal CV | Future advisory text | **Yes** |
| **Fuel Consumption** | Tonnes/day | Noon reports / AIS + weather | Speed, draft, displacement, Beaufort scale, current | Physics-informed Ridge / GBDT | MAPE, $R^2$; Vessel-grouped CV | Engine RPM post-hoc | **Moderate** (needs noon reports) |
| **Port Congestion** | Anchorage wait time (hours) | AIS anchorage dwell times | Queue length, berth utilization, day-of-week | LightGBM / SARIMAX | MAE, RMSE; Rolling-origin CV | Future berth assignments | **Yes** |

---

## 7. Algorithm & Optimization Assessment

1. **Graph Routing (Dijkstra vs. A* & K-Shortest):**
   - On a 13-node graph, Dijkstra/Yen's algorithm (`shortest_simple_paths`) is instantaneous. If scaled to a 5,000+ node global maritime grid (e.g., SEAROUTE / Eurostat), **A\*** with Haversine heuristic is essential for single-pair queries, and **Yen's K-shortest** or **Contraction Hierarchies** for fast alternatives.
2. **Multi-Objective & Speed Optimization:**
   - Currently, speed is discretized to 4 values `(12, 14, 16, 18)`. Continuous or per-leg speed optimization (slow steaming in high-fuel/low-risk legs, speeding up before congested ports) can be solved via **Dynamic Programming** or **NSGA-II** when coupled with non-linear weather/risk.
   - *Recommendation:* Do **not** add Reinforcement Learning or Bayesian Optimization yet—they add complexity without data to support them. **NSGA-II** (via `pymoo`) is justified only when optimizing continuous per-leg speeds + route selection simultaneously.
3. **Monte Carlo & Robust Optimization:**
   - Currently simulates duration only. **Upgrade:** Simulate **joint cost and duration** inside the Monte Carlo loop (so fuel, charter, and demurrage penalties reflect stochastic delays), and compute **CVaR (Conditional Value at Risk, e.g., 95%)** alongside P90.
   - **Sensitivity:** Replace `flips()` ad-hoc 0.05 increments with exact **LP/algebraic weight-space sensitivity** or **Sobol indices** for input parameter uncertainty.

---

## 8. Real-World Data Integration

To avoid silent synthetic fallbacks, the system must implement an explicit **Mode Banner**: `LIVE MODE` vs. `SIMULATION MODE (Synthetic/Historical)`.

| Domain | Free / Open Sources | Paid / Commercial Sources | Format & Update Freq |
| :--- | :--- | :--- | :--- |
| **AIS Vessel Tracking** | AISStream.io (free WebSocket, rate-limited), NOAA MarineCadastre (historical US) | MarineTraffic, Spire Maritime, VesselFinder | JSON/WebSocket (real-time) or Parquet/CSV (historical) |
| **Maritime Advisories** | UKMTO (RSS/HTML), MARAD (RSS/HTML), NGA NAVAREA warnings | Dryad Global, Lloyd's List Intelligence | RSS/XML/HTML (hourly/daily) |
| **Weather & Ocean** | Open-Meteo Marine API (free, no key, wave/swell/wind), NOAA GFS/WW3 | StormGeo, DTN | JSON/GRIB2 (6-hourly) |
| **Port Congestion** | IMF PortWatch (free, daily port call & disruption data) | Portcast, Project44 | REST/CSV (daily/weekly) |
| **Fuel & Carbon** | EU ETS / Ember carbon price feeds (delayed/daily) | Ship & Bunker, Argus, S&P Global | REST/CSV (daily) |
| **Routing / Ports** | UN/LOCODE, Searoutes (open-source Python `searoute` package / Eurostat) | Dataloy, Veson IMOS | GeoJSON / Shapefile (static/quarterly) |

---

## 9. Ten Innovative Feature Proposals

1. **Maritime Geopolitical Risk Intelligence:** Automated ingestion of UKMTO/MARAD feeds with NER + temporal decay (risk decays if no new incident in $T$ days). *Impact:* High; turns static text box into live intelligence.
2. **Digital Twin of a Voyage:** Step-by-step leg simulation with live weather (Open-Meteo) + dynamic speed profile. *Impact:* High; bridges ML and operations research.
3. **Counterfactual Route Explanations:** *"Why not Suez?"* -> *"Suez would save 11.2 days but adds \$400k toll + \$90k war-risk + 24% disruption chance."* *Impact:* Very High for decision-support interviews.
4. **Uncertainty-Aware Recommendations (CVaR & Confidence Intervals):** Show P10/P50/P90 bands and CVaR instead of single-point estimates.
5. **Adaptive Route Re-optimization:** Mid-voyage re-routing trigger when a new advisory or storm hits a downstream waypoint.
6. **Fuel vs. Carbon (CII / EU ETS) Trade-off Intelligence:** Model IMO Carbon Intensity Indicator (CII) ratings (A–E) and EU ETS compliance costs per route.
7. **What-If Scenario Simulator:** Pre-built shock templates (e.g., *"Suez Canal Closure"*, *"Red Sea Escalation"*, *"Bunker Spike +40%"*).
8. **Dynamic Disruption Propagation:** Graph-based spillover (e.g., Suez closure increases Cape Town & Durban congestion/delay by +X%).
9. **Multi-Vessel Fleet Optimization:** Allocate $N$ vessels across $M$ routes under shared port capacity constraints.
10. **AI-Generated Operational Briefing:** Structured executive summary (LLM-generated from deterministic numbers, never hallucinating figures) exportable to PDF/Markdown.

---

## 10. Recommended Future Architecture

Keep it **modular and pragmatic**—avoid microservices. A **FastAPI backend + Streamlit (or React) frontend + SQLite/DuckDB (or PostgreSQL/PostGIS)** is the sweet spot.

```mermaid
flowchart LR
    Sources["External APIs (Open-Meteo, UKMTO, IMF PortWatch)"] --> Ingest["Ingestion & Validation (Pydantic)"]
    Ingest --> DB[("SQLite / PostgreSQL + PostGIS")]
    DB --> API["FastAPI Backend (/routes, /risk, /simulate)"]
    ML["ML Registry (Calibrated NLP + ETA Model)"] --> API
    API --> UI["Streamlit Dashboard"]
```

---

## 11. Suggested Folder Structure

```text
deep-sea-pilot/
├── app/
│   ├── main.py                 # Streamlit UI entry point
│   └── components/             # Map, risk panel, Pareto chart, scenario sim
├── api/
│   ├── main.py                 # FastAPI app & health checks
│   └── schemas.py              # Pydantic request/response contracts
├── pilot/
│   ├── core/                   # Config, logging, exceptions
│   ├── data/                   # Loaders, schemas, live vs. simulation mode
│   ├── ml/                     # Training, evaluation, inference, model registry
│   ├── routing/                # Graph, A*/Yen's, speed optimization
│   ├── simulation/             # Joint cost-delay Monte Carlo, CVaR
│   └── decision/               # Pareto, ranking, counterfactuals, sensitivity
├── data/                       # Versioned datasets (advisories, ports, eval)
├── tests/                      # Unit, integration, ML eval, data validation
├── pyproject.toml              # Dependencies, ruff, mypy, pytest config
└── Dockerfile
```

---

## 12. Testing & Quality Strategy

- **Unit Tests:** Test `pareto()`, `normalise()`, `rank()`, `simulate()` (seed reproducibility), `find_paths()` (disconnected graph handling), and alias word-boundary matching.
- **ML Evaluation Tests:** Automated pytest gate asserting Macro-F1 $\ge 0.80$ and ECE $\le 0.10$ on a held-out test set.
- **Data Validation:** Pydantic schemas for all node/edge/advisory inputs.
- **Code Quality:** `ruff` (linting/formatting), `mypy` (strict type hints), GitHub Actions CI running `pytest` + `ruff` on every PR.

---

## 13. UI/UX Transformation Plan

1. **Data Freshness & Mode Banner:** Explicit badge showing `SIMULATION MODE` or `LIVE MODE (Updated: HH:MM UTC)`.
2. **Interactive Maritime Map:** Use `pydeck` or `folium` with curved great-circle / sea-lane polylines instead of straight lines crossing continents.
3. **Decision-First Layout:** Top KPI cards with P10–P90 uncertainty ranges, Pareto front scatter plot (Cost vs. Days, sized by CO₂), and a "Counterfactuals & Why This Route" panel.

---

## 14. Interview Readiness Assessment

- **Current Strengths:** Clean code, end-to-end thinking (NLP -> Graph -> Monte Carlo -> Pareto -> Sensitivity), honest documentation of limits in `GUIDE.md`.
- **Weaknesses an Interviewer Will Expose:**
  1. *"Your NLP model trains on 24 sentences—how do you know it works?"* (No test set, no metrics).
  2. *"Why is fuel deterministic while charter is P90?"* (Inconsistent risk accounting).
  3. *"What happens if two advisories mention the same port?"* (Multiplicative bug).
  4. *"Why does your map cross Africa?"* (Schematic straight lines).
- **Likely Interview Questions:** Time complexity of Yen's K-shortest paths & $O(N^2)$ Pareto; rank reversal in min-max normalization; handling negation in TF-IDF vs. Transformers; calibrating probabilities; preventing data leakage in ETA prediction.

---

## 15. Prioritized Implementation Roadmap (4–6 Weeks)

### P0 — Critical Corrections (Week 1)
- Fix `pytest` in `.venv`, add comprehensive unit tests.
- Fix word-boundary alias matching, multiplicative risk bug, and fuel/charter Monte Carlo consistency.
- Add `@st.cache_data`, type hints, and Pydantic schemas.
- **Acceptance Criteria:** `pytest` passes with >85% coverage on `pilot/`; zero known math/logic bugs.

### P1 — Core Intelligence (Weeks 2–3)
- Curate 500+ labelled advisories; train & evaluate calibrated NLP model (TF-IDF baseline + DeBERTa-v3-small) with negation handling.
- Integrate Open-Meteo Marine API + `searoute` sea-lane geometry.
- **Acceptance Criteria:** NLP Macro-F1 $\ge 0.80$ on held-out test set; real sea-lane map rendering; explicit Live/Simulation mode toggle.

### P2 — Differentiating Features (Weeks 4–5)
- Joint cost-delay Monte Carlo with CVaR(95%).
- Counterfactual route explanations & What-If Scenario Simulator.
- **Acceptance Criteria:** Dashboard displays P10/P50/P90 + CVaR and counterfactuals for any selected route.

### P3 — Production Maturity (Week 6)
- FastAPI backend separation, structured logging, `ruff` + `mypy` + GitHub Actions CI, Dockerization, and updated `README.md`.
- **Acceptance Criteria:** `docker compose up` launches API + UI cleanly; CI pipeline green.
