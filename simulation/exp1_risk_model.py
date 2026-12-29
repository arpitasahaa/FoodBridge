# Experiment 1 | Risk model comparison and feature importance
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

from .config import FEATURES
from .risk_model import datasets, fitted_models
from .runner import save


def main():
    data = datasets()
    models = fitted_models()
    Xtr, ytr, Xte, yte = data["Xtr"], data["ytr"], data["Xte"], data["yte"]
    print(f"train rows {len(ytr)}  test rows {len(yte)}  positive rate {ytr.mean():.3f}")

    hours_left = -Xte[:, FEATURES.index("hours_left")]
    rows = [dict(model="Hours left rule", auc=roc_auc_score(yte, hours_left),
                 average_precision=average_precision_score(yte, hours_left), f1=np.nan, brier=np.nan)]
    for name, model in models.items():
        proba = model.predict_proba(Xte)[:, 1]
        train_proba = model.predict_proba(Xtr)[:, 1]
        grid = np.linspace(.1, .9, 33)
        threshold = grid[np.argmax([f1_score(ytr, train_proba >= t) for t in grid])]
        rows.append(dict(model=name, auc=roc_auc_score(yte, proba),
                         average_precision=average_precision_score(yte, proba),
                         f1=f1_score(yte, proba >= threshold), brier=brier_score_loss(yte, proba)))
    metrics = pd.DataFrame(rows)
    print(metrics.round(3).to_string(index=False))
    save(metrics, "classifier_metrics.csv")

    subset = np.random.default_rng(0).choice(len(yte), 8000, replace=False)
    result = permutation_importance(models["Gradient boosting"], Xte[subset], yte[subset], scoring="roc_auc",
                                    n_repeats=5, random_state=0, n_jobs=2)
    importance = pd.Series(result.importances_mean, index=FEATURES, name="auc_drop").sort_values(ascending=False)
    print(importance.head(8).round(4).to_string())
    save(importance.rename_axis("feature").reset_index(), "feature_importance.csv")


if __name__ == "__main__":
    main()
