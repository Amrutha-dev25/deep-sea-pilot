# How Deep Sea Pilot works

## Run it
Needs Python 3.10+. In this folder:

    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

## Pipeline
1. **Advisories**: TF-IDF + logistic regression trained from `data/advisories.csv`. A negation rule and a low-confidence flag ask for human review. Places match whole words. Each place takes its worst advisory once.
2. **Routes**: 4 shortest paths plus one avoiding each chokepoint, at 4 speeds. Closed waypoints are removed.
3. **Joint simulation**: 4,000 voyages per option. Sailing burns fuel by the cube of speed; waiting burns 3 t/day. Cost, days and CO2 come from the same voyages, giving expected cost, CVaR 95% and P10/P50/P90 days.
4. **Decide**: deadline filter (on P90), Pareto front, weighted min-max ranking.
5. **Explain**: runner-up comparison, "why not via X", robustness, weight changes that flip the pick.

## Questions you should be able to answer
- *How good is the model?* Open the classifier panel in the app and quote those numbers, with the caveat that the sentences were written for the demo.
- *Why P90 for the deadline but the mean for cost?* The deadline is about reliability; budgets use expected cost, with CVaR showing the bad tail.
- *Weakness of min-max ranking?* Adding or removing an option can change the order of others.

## Limits
- Hand-entered network and probabilities; no live feeds or weather.
- Small synthetic text dataset. Cross-validation accuracy is about 40% (chance is 33%), far below the held-out score, so the held-out set is too similar to training to be trusted; the negation rule is crude; probabilities are not calibrated.
- One vessel type. Disruptions are independent of each other and of arrival time.
- Map geometry comes from the `searoute` package and is visual only; distances still come from the hand-entered table.

## Next steps
Label real advisories (UKMTO, MARAD), add Open-Meteo marine weather, use sea-lane distances in the graph.
