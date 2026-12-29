# FoodBridge simulation | Shared helpers for experiments
import numpy as np
from scipy import stats

from .config import RESULTS
from .engine import run


def waste_rates(policy, seeds, **kw):
    return np.array([run(seed, policy, **kw)["waste_rate"] for seed in seeds]) * 100


def paired(a, b):
    diff = a - b
    p = np.nan if not diff.any() else stats.ttest_rel(a, b)[1]
    return dict(mean_diff_pp=diff.mean(), p_value=p, wins=int((diff > 0).sum()), runs=len(diff))


def save(frame, name, index=False):
    RESULTS.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RESULTS / name, index=index)
    print(f"saved results/{name}")
