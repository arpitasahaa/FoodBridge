# FoodBridge simulation | Risk labels, model training and cached models
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import CACHE, FEATURES, TEST_SEEDS, TRAIN_SEEDS
from .engine import run

TIME_ONLY = [FEATURES.index(n) for n in ("hours_left", "hours_since_post", "life_fraction_left")]


def build_dataset(seeds, policy):
    X, y = [], []
    for seed in seeds:
        res = run(seed, policy, collect_snap=True)
        expired = {id(p) for p in res["posts"]}
        posts = res["all_posts"]
        for (i, feats, remaining) in res["snaps"]:
            if id(posts[i]) in expired:
                X.append(feats)
                y.append(1 if posts[i]["rem"] >= 0.5 * remaining else 0)
    return np.array(X), np.array(y)


def new_models():
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=20, n_jobs=2, random_state=0),
        "Gradient boosting": HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=24,
                                                            l2_regularization=1.0, random_state=0),
    }


def datasets():
    path = CACHE / "datasets.joblib"
    if path.exists():
        return joblib.load(path)
    Xa, ya = build_dataset(TRAIN_SEEDS, "newest")
    Xb, yb = build_dataset(TRAIN_SEEDS, "expiry")
    Xte, yte = build_dataset(TEST_SEEDS, "newest")
    data = dict(Xtr=np.vstack([Xa, Xb]), ytr=np.concatenate([ya, yb]), Xte=Xte, yte=yte)
    CACHE.mkdir(exist_ok=True)
    joblib.dump(data, path)
    return data


def fitted_models():
    path = CACHE / "models.joblib"
    if path.exists():
        return joblib.load(path)
    data = datasets()
    models = new_models()
    for model in models.values():
        model.fit(data["Xtr"], data["ytr"])
    CACHE.mkdir(exist_ok=True)
    joblib.dump(models, path)
    return models


def risk_scorer():
    model = fitted_models()["Gradient boosting"]
    return lambda feats: model.predict_proba(feats)[:, 1]


def time_only_scorer():
    data = datasets()
    model = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=24,
                                           l2_regularization=1.0, random_state=0)
    model.fit(data["Xtr"][:, TIME_ONLY], data["ytr"])
    return lambda feats: model.predict_proba(feats[:, TIME_ONLY])[:, 1]
