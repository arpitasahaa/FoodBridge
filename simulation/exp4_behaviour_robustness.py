# Experiment 4 | Robustness to collector behaviour assumptions
import pandas as pd

from .config import ROBUSTNESS_SEEDS
from .risk_model import risk_scorer
from .runner import paired, save, waste_rates

SCENARIOS = [
    ("Baseline settings", {}, {}),
    ("Attention fades faster", dict(attention_continue=0.55), {}),
    ("Attention lasts longer", dict(attention_continue=0.92), {}),
    ("Collectors care more about distance", dict(distance_weight=0.45), {}),
    ("Collectors ignore distance", dict(distance_weight=0.08), {}),
    ("No penalty for small leftovers", dict(small_leftover_penalty=0.0), {}),
    ("Claims released more often", dict(release_probability=0.20), {}),
    ("Fewer donor posts per day", {}, dict(posts_per_day=20)),
    ("More donor posts per day", {}, dict(posts_per_day=45)),
]


def main():
    scorer = risk_scorer()
    rows = []
    for name, behaviour, world in SCENARIOS:
        kw = dict(scorer=scorer, behaviour=behaviour, world_kw=world)
        newest = waste_rates("newest", ROBUSTNESS_SEEDS, **kw)
        expiry = waste_rates("expiry", ROBUSTNESS_SEEDS, **kw)
        risk = waste_rates("risk", ROBUSTNESS_SEEDS, **kw)
        test = paired(expiry, risk)
        rows.append(dict(scenario=name, newest=newest.mean(), expiry=expiry.mean(), risk=risk.mean(),
                         risk_gain_over_expiry=test["mean_diff_pp"], p_value=test["p_value"],
                         risk_wins=test["wins"], runs=test["runs"]))
        print(rows[-1])
    save(pd.DataFrame(rows), "behaviour_robustness.csv")


if __name__ == "__main__":
    main()
