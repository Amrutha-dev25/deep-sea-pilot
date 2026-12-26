# How Deep Sea Pilot works

## Run it
Needs Python 3.10+. In this folder:

    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

## Pipeline
1. **Read advisories** (`pilot/risk.py`): TF-IDF + logistic regression labels each line calm, elevated or severe. Place names are matched by keyword, and that place's disruption probability is multiplied by 0.6, 1.6 or 3.0.
2. **Find routes** (`pilot/routing.py`): the maritime network is a graph. We take the 4 shortest simple paths, plus the shortest path avoiding each chokepoint, then try 4 speeds for each.
3. **Price each option**: daily fuel rises with the cube of speed. Cost = fuel + time charter + carbon + tolls + war-risk premium.
4. **Simulate delay**: 4,000 Monte Carlo voyages give the 90th percentile duration and the chance of any disruption.
5. **Filter**: apply the deadline, then keep the Pareto front (options nothing else beats).
6. **Rank**: each objective is scaled 0 to 1 and weighted by your priorities. Lowest total wins.
7. **Explain**: trade-offs against the runner-up, robustness over 3,000 random weightings, and which priority change would flip the pick.

## Example to try
Keep Mumbai to Rotterdam. Delete the Red Sea advisory, note the pick, then add it back.
Then raise the CO2 weight and watch the speed and route.

## Limits (say these in a viva or interview)
- Ports, distances, probabilities, tolls and prices are hand-entered estimates, not live data.
- The classifier learns from 24 example sentences. It is a demonstration, misreads unfamiliar wording and ignores negation; check its table.
- One vessel type; no weather forecasts, currents or canal size limits.
- The map draws straight segments, some of which cross land.

## Next steps
Real AIS and weather data, a larger labelled advisory set with a measured accuracy, and calibrating delay probabilities from port records.
