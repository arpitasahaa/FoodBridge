# Experiment 3 | Waste as collector supply changes
import pandas as pd

from .config import SUPPLY_LEVELS, SUPPLY_SEEDS
from .risk_model import risk_scorer
from .runner import save, waste_rates


def main():
    scorer = risk_scorer()
    rows = []
    for n in SUPPLY_LEVELS:
        row = {"collectors": n}
        for policy in ("newest", "expiry", "risk"):
            row[policy] = waste_rates(policy, SUPPLY_SEEDS, scorer=scorer, world_kw=dict(n_coll=n)).mean()
        rows.append(row)
        print(row)
    save(pd.DataFrame(rows), "supply_sensitivity.csv")


if __name__ == "__main__":
    main()
