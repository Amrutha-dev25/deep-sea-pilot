# deep-sea-pilot
# AI decision-support system for maritime route optimization

## Background
Global maritime shipping involves complex decisions related to route selection.
Shipping managers must balance multiple competing factors such as cost, delay risk,
geopolitical uncertainty, and environmental regulations.

Currently, these decisions are often made using static rules or human intuition,
which does not scale well with increasing data complexity.

## User
The primary user is a **shipping operations manager** responsible for selecting
optimal routes for cargo vessels.

## Core Problem
Given multiple possible shipping routes, each with different risks, costs, and
constraints, the user needs an intelligent system that can:

- Compare trade-offs across routes
- Explain reasoning clearly
- Support decision-making, not just prediction

## Why This Is Hard
- Multiple objectives conflict (cost vs delay vs emissions)
- Risk factors are qualitative and dynamic
- Traditional ML models lack explainability for decision support

## Run
    pip install -r requirements.txt
    streamlit run app.py
    python -m pytest

See GUIDE.md for how it works.
