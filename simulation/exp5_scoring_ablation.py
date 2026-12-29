# Experiment 5 | Scoring rule and refresh interval ablation
import pandas as pd

from .config import ABLATION_SEEDS
from .risk_model import risk_scorer, time_only_scorer
from .runner import paired, save, waste_rates


def main():
    full, time_only = risk_scorer(), time_only_scorer()
    variants = [
        ("Expiry first", "expiry", {}),
        ("Risk only", "risk", dict(scorer=full, rem_power=0.0)),
        ("Risk times root of servings left (selected)", "risk", dict(scorer=full, rem_power=0.5)),
        ("Risk times servings left", "risk", dict(scorer=full, rem_power=1.0)),
        ("Time only model, root of servings left", "risk", dict(scorer=time_only, rem_power=0.5)),
        ("Selected score, refresh every 60 minutes", "risk", dict(scorer=full, refresh_steps=4)),
        ("Selected score, refresh every 120 minutes", "risk", dict(scorer=full, refresh_steps=8)),
        ("Selected score, refresh every 240 minutes", "risk", dict(scorer=full, refresh_steps=16)),
    ]
    rates = {name: waste_rates(policy, ABLATION_SEEDS, **kw) for name, policy, kw in variants}
    reference = rates["Risk times root of servings left (selected)"]
    rows = []
    for name, _, _ in variants:
        test = paired(rates[name], reference)
        rows.append(dict(variant=name, waste_mean=rates[name].mean(), waste_sd=rates[name].std(ddof=1),
                         extra_waste_vs_selected=test["mean_diff_pp"], p_value=test["p_value"]))
        print(rows[-1])
    save(pd.DataFrame(rows), "scoring_ablation.csv")


if __name__ == "__main__":
    main()
