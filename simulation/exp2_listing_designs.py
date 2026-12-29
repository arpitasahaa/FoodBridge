# Experiment 2 | Four listing designs on paired runs
import numpy as np
import pandas as pd

from .config import AREAS, EVAL_SEEDS, NEAR_CANDIDATES, NEAR_VALIDATION_SEEDS, TYPES
from .engine import POLICIES, run
from .risk_model import risk_scorer
from .runner import paired, save


def main():
    scorer = risk_scorer()

    validation = pd.DataFrame([
        dict(near_k=k, waste_percent=np.mean([run(s, "risknear", scorer=scorer, near_k=k)["waste_rate"]
                                              for s in NEAR_VALIDATION_SEEDS]) * 100)
        for k in NEAR_CANDIDATES])
    save(validation, "nearness_validation.csv")
    near_k = float(validation.loc[validation["waste_percent"].idxmin(), "near_k"])
    print(f"nearness decay chosen on validation seeds: {near_k}")

    per_seed, by_area, by_type = [], {p: {} for p in POLICIES}, {p: {} for p in POLICIES}
    for seed in EVAL_SEEDS:
        row = {"seed": seed}
        for policy in POLICIES:
            res = run(seed, policy, scorer=scorer, near_k=near_k)
            row[policy] = res["waste_rate"] * 100
            row[policy + "_posted"] = res["posted"]
            row[policy + "_rescued"] = res["posted"] - res["wasted"]
            for p in res["posts"]:
                for table, key in ((by_area[policy], p["area"]), (by_type[policy], p["ty"])):
                    wasted, posted = table.get(key, (0, 0))
                    table[key] = (wasted + p["rem"], posted + p["qty"])
        per_seed.append(row)
    frame = pd.DataFrame(per_seed)
    save(frame, "listing_designs_per_run.csv")

    summary = pd.DataFrame([dict(policy=p, mean=frame[p].mean(), sd=frame[p].std(ddof=1),
                                 ci95=1.96 * frame[p].std(ddof=1) / np.sqrt(len(frame))) for p in POLICIES])
    print(summary.round(2).to_string(index=False))
    save(summary, "listing_designs_summary.csv")

    pairs = [("newest", "risk"), ("newest", "risknear"), ("expiry", "risk"), ("expiry", "risknear"),
             ("newest", "expiry"), ("risk", "risknear")]
    tests = pd.DataFrame([dict(baseline=a, candidate=b, **paired(frame[a].values, frame[b].values)) for a, b in pairs])
    print(tests.round(4).to_string(index=False))
    save(tests, "listing_designs_paired_tests.csv")

    days = len(list(EVAL_SEEDS)) * 21
    extra = ((frame["risk_rescued"] - frame["newest_rescued"]).mean()) / 21
    print(f"extra servings rescued per day, risk vs newest: {extra:.1f}  ({days} simulated days)")

    breakdown = []
    for policy in POLICIES:
        areas = {a: w / q * 100 for a, (w, q) in by_area[policy].items() if q > 400}
        row = dict(policy=policy, worst_area=AREAS[max(areas, key=areas.get)], worst_area_waste=max(areas.values()),
                   area_sd=np.std(list(areas.values())))
        row.update({"waste_" + TYPES[t].lower().replace(" & ", "_").replace(" ", "_"): w / q * 100
                    for t, (w, q) in by_type[policy].items()})
        breakdown.append(row)
    save(pd.DataFrame(breakdown), "listing_designs_breakdown.csv")


if __name__ == "__main__":
    main()
