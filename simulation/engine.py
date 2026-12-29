# FoodBridge simulation | Discrete time engine for donors, collectors and listing designs
import numpy as np

from .config import (AREAS, BEHAVIOUR, COLL_W, DIST, DIURNAL, DONOR_W, FEATURES, NA, POST_HOURS, STEP_HOURS,
                     T_EXP, T_QTY, T_SHARE)

POLICIES = ("newest", "expiry", "risk", "risknear")


def make_world(rng, n_coll=60, posts_per_day=30, sess_rate=1.6):
    homes = rng.choice(NA, n_coll, p=COLL_W)
    pref = rng.dirichlet(np.ones(5) * 1.2, n_coll) * 5
    need_med = rng.lognormal(np.log(14), .35, n_coll)
    rate = rng.gamma(2.0, sess_rate / 2.0, n_coll)
    return dict(homes=homes, pref=pref, need_med=need_med, rate=rate, ppd=posts_per_day)


def build_features(posts, open_ids, t, hod, dow):
    X = np.zeros((len(open_ids), len(FEATURES)))
    area_open = np.zeros(NA)
    total = 0
    for i in open_ids:
        area_open[posts[i]["area"]] += posts[i]["rem"]
        total += posts[i]["rem"]
    for k, i in enumerate(open_ids):
        p = posts[i]
        X[k, p["ty"]] = 1
        X[k, 5] = p["rem"]
        X[k, 6] = p["rem"] / p["qty"]
        X[k, 7] = p["exp"] - t
        X[k, 8] = t - p["t0"]
        X[k, 9] = hod
        X[k, 10] = 1 if dow >= 5 else 0
        X[k, 11] = COLL_W[p["area"]] * 100
        X[k, 12] = area_open[p["area"]] - p["rem"]
        X[k, 13] = total
        X[k, 14] = len(open_ids)
        X[k, 15] = np.log1p(p["qty"])
        X[k, 16] = (p["exp"] - t) / max(p["exp"] - p["t0"], 1e-6)
    return X


def run(seed, policy, days=21, world_kw=None, behaviour=None, scorer=None, collect_snap=False,
        near_k=0.05, rem_power=0.5, refresh_steps=2):
    beh = {**BEHAVIOUR, **(behaviour or {})}
    rng = np.random.default_rng(seed + 500_000)
    rng_posts = np.random.default_rng(seed)
    world = make_world(np.random.default_rng(seed + 10_000), **(world_kw or {}))
    nsteps = int(days * 24 / STEP_HOURS)
    posts, open_ids, snaps, releases, risk_cache = [], [], [], [], {}
    n_coll = len(world["homes"])
    session_p = world["rate"][:, None] * DIURNAL[None, :] * STEP_HOURS

    for s in range(nsteps):
        t = s * STEP_HOURS
        hod = int(t % 24)
        dow = int(t // 24) % 7

        for _ in range(rng_posts.poisson(world["ppd"] * POST_HOURS[hod] * STEP_HOURS)):
            ty = rng_posts.choice(5, p=T_SHARE)
            qty = int(np.clip(rng_posts.lognormal(*T_QTY[ty]), 3, 400))
            lo, hi = T_EXP[ty]
            hours = rng_posts.uniform(lo, hi)
            posts.append(dict(t0=t, ty=ty, qty=qty, rem=qty, area=rng_posts.choice(NA, p=DONOR_W),
                              exp=t + hours, hrs=hours, claimed=0, collected=0))
            open_ids.append(len(posts) - 1)

        if releases:
            pending = []
            for (release_at, pi, q) in releases:
                if release_at <= t:
                    p = posts[pi]
                    if p["exp"] > t:
                        p["rem"] += q
                        p["claimed"] -= q
                        if pi not in open_ids:
                            open_ids.append(pi)
                else:
                    pending.append((release_at, pi, q))
            releases = pending

        open_ids = [i for i in open_ids if posts[i]["rem"] > 0 and posts[i]["exp"] > t]
        if not open_ids:
            continue

        if s % refresh_steps == 0:
            feats = build_features(posts, open_ids, t, hod, dow)
            if collect_snap:
                for k, i in enumerate(open_ids):
                    snaps.append((i, feats[k].copy(), posts[i]["rem"]))
            if policy.startswith("risk"):
                risk = scorer(feats)
                risk_cache = {i: risk[k] for k, i in enumerate(open_ids)}

        for c in np.nonzero(rng.random(n_coll) < session_p[:, hod])[0]:
            cand = [i for i in open_ids if posts[i]["rem"] > 0 and posts[i]["exp"] > t]
            if not cand:
                break
            home = world["homes"][c]
            if policy == "newest":
                order = sorted(cand, key=lambda i: -posts[i]["t0"])
            elif policy == "expiry":
                order = sorted(cand, key=lambda i: posts[i]["exp"])
            elif policy == "risk":
                order = sorted(cand, key=lambda i: -risk_cache.get(i, 0.0) * posts[i]["rem"] ** rem_power)
            else:
                order = sorted(cand, key=lambda i: -risk_cache.get(i, 0.0) * posts[i]["rem"] ** rem_power
                               * np.exp(-near_k * DIST[home, posts[i]["area"]]))
            need = int(np.clip(rng.lognormal(np.log(world["need_med"][c]), .5), 1, 150))
            for i in order[:12]:
                p = posts[i]
                dist = DIST[home, p["area"]]
                if p["exp"] - t < dist / beh["speed_kmh"] + 0.2:
                    continue
                z = (beh["base_logit"] + beh["taste_weight"] * (world["pref"][c, p["ty"]] - 1)
                     - beh["distance_weight"] * dist)
                if p["rem"] < beh["small_leftover_share"] * need:
                    z -= beh["small_leftover_penalty"]
                if rng.random() < 1 / (1 + np.exp(-z)):
                    q = min(need, p["rem"])
                    p["rem"] -= q
                    p["claimed"] += q
                    if rng.random() < beh["release_probability"]:
                        releases.append((t + rng.uniform(.5, 2.0), i, q))
                    else:
                        p["collected"] += q
                    break
                if rng.random() > beh["attention_continue"]:
                    break

    expired = [p for p in posts if p["exp"] <= nsteps * STEP_HOURS]
    posted = sum(p["qty"] for p in expired)
    wasted = sum(p["rem"] for p in expired)
    return dict(posted=posted, wasted=wasted, n=len(expired), posts=expired, all_posts=posts,
                waste_rate=wasted / max(posted, 1), snaps=snaps)
