"""Does "expected loves per service" point to the service that holds a viewer's future loves?

    python training/confirm_service_fit.py --data-dir ml-32m

Needs a TMDB key in .streamlit/secrets.toml (streaming availability comes from TMDB / JustWatch).

Setup: MovieLens 32M 1-in-5 sample and time split (as the other tests), 3,000 held-out viewers (seed 61),
3 random likes each. Pool: the 3,000 most-loved training movies, mapped to where they stream in the US
today. The shipped fan ranking ranks the pool for each viewer; each of the top 40 gets its calibrated
chance of being loved (data/love_chance.json). Service fit = the sum of those chances per service.
Truth: the service that carries the most of the viewer's held-out loves (viewers with 2+ held-out loves
on some service).

Rules, written before running:
- Baseline: the service with the biggest catalog in the pool. Also reported: the most popular service.
- Validity: the baseline must beat picking a service at random (paired-bootstrap lower bound above 0).
- Ships only if service fit at top 40 (the app's setting) names a top-loves service at least 2% more often
  than the baseline (relative) AND the paired-bootstrap 95% interval of the difference is above zero.
  Top 20 and top 80 are reported too, to show the result doesn't hinge on the cutoff; they don't decide.
- Ranking: the app's fan ranking (item-kNN routed to RP3beta / EASE). In the app, the learned ranker
  re-weights it with content and popularity; that difference is stated in the README.
Known limit: availability is today's, while the ratings are older; availability changes over time.

Writes data/service_fit_confirm.json ("ships": true or false).

Whole-catalog re-test (same rules, written before running): --pool all ranks every MovieLens movie that streams
on a service today (data/service_index.json) instead of the 3,000 most-loved. Writes
data/service_fit_full_confirm.json. The app scores Your Services' top picks from the whole catalog only if
this re-test ships; otherwise it keeps the original pool's setup.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
from benchmark_cf import N_EVAL, load_sample, matrix  # noqa: E402
from evaluate_long_tail import shipped_ranker  # noqa: E402
from train_cf import paired_bootstrap, time_split  # noqa: E402

POOL, TOP_N, MIN_REL_GAIN, SEED = 3000, 40, 0.02, 61


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="ml-32m")
    ap.add_argument("--user-sample", type=int, default=5)
    ap.add_argument("--pool", default="3000", help='"3000" (the original test) or "all": every movie on a service, '
                    'from data/service_index.json; writes data/service_fit_full_confirm.json')
    args = ap.parse_args()
    full = args.pool == "all"
    from src.ui.watch import STREAMING_SERVICES, movie_on_services
    from src.watch_providers import get_watch_availability_batch
    from src.service_fit import chance_from_top_pct

    pos, n_items = load_sample(args.data_dir, args.user_sample, 20)
    train, test = time_split(pos)
    X = matrix(train, n_items)
    fans = np.asarray(X.sum(axis=0)).ravel()
    pool = np.argsort(-fans)[:POOL]
    in_pool = np.zeros(n_items, bool); in_pool[pool] = True
    movies = pd.read_csv(Path(args.data_dir) / "movies.csv").set_index("movieId")
    item_movie = pos.drop_duplicates("item").set_index("item")["movieId"]

    def title_year(i):
        t = str(movies.loc[item_movie[i], "title"])
        year = int(t[-5:-1]) if t.endswith(")") and t[-5:-1].isdigit() else 0
        name = t[:-7].strip() if year else t
        if name.endswith(", The"):
            name = "The " + name[:-5]
        return name, year

    names = [n for n in STREAMING_SERVICES if not n.startswith("Free")]
    if full:
        from full_pool import full_catalog
        in_pool, on = full_catalog(args.data_dir, pos, n_items, names)
    else:
        keys = {int(i): title_year(int(i)) for i in pool}
        avail = get_watch_availability_batch(tuple(keys.values()), "US") or {}
        on = {n: np.array([in_pool[i] and movie_on_services(avail.get(keys[int(i)][0]), [n]) for i in range(n_items)])
              for n in names}
    catalog = max(names, key=lambda n: int(on[n].sum()))
    popular = max(names, key=lambda n: float(fans[on[n]].sum()))
    print(f"pool {int(in_pool.sum()) if full else POOL}, catalog leader {catalog}, popularity leader {popular}", flush=True)

    tb = train.sort_values("timestamp").groupby("userId")["item"].apply(list)
    te = test.groupby("userId")["item"].apply(set)
    bench = json.loads((ROOT / "data" / "cf_benchmark.json").read_text())
    rank = shipped_ranker(X, float(bench["results"]["item-kNN"]["params"][0]))
    rng = np.random.default_rng(SEED)
    eligible = [u for u in te.index if u in tb.index and len(tb[u]) >= 3]
    viewers = list(rng.choice(eligible, min(len(eligible), 4 * N_EVAL), replace=False))

    hit_fit, hit_cat, hit_pop, hit_rand, used = [], [], [], [], 0
    extra = {20: [], 80: []}
    for u in viewers:
        loves = [i for i in te[u] if in_pool[i]]
        per = {n: sum(1 for i in loves if on[n][i]) for n in names}
        best = max(per.values()) if per else 0
        if best < 2:
            continue
        truth = {n for n, c in per.items() if c == best}
        hist = tb[u]
        seeds = np.asarray([hist[i] for i in sorted(rng.choice(len(hist), 3, replace=False))])
        s = np.asarray(rank(seeds), dtype=float)
        s[hist] = -np.inf
        s[~in_pool] = -np.inf
        order = np.argsort(-s[in_pool]); n_pool = int(in_pool.sum())
        ranked = np.flatnonzero(in_pool)[order]
        ch = [chance_from_top_pct(100.0 * (k + 1) / n_pool) or 0.0 for k in range(80)]
        for n_top in (20, 80):
            exp_n = {n: sum(ch[k] for k, i in enumerate(ranked[:n_top]) if on[n][i]) for n in names}
            extra[n_top].append(float(max(names, key=lambda n: exp_n[n]) in truth))
        exp = {n: sum(ch[k] for k, i in enumerate(ranked[:TOP_N]) if on[n][i]) for n in names}
        pick = max(names, key=lambda n: exp[n])
        hit_fit.append(float(pick in truth)); hit_cat.append(float(catalog in truth)); hit_pop.append(float(popular in truth))
        hit_rand.append(len(truth) / len(names))
        used += 1
        if used >= N_EVAL:
            break

    a, b, c, r = (np.asarray(x) for x in (hit_fit, hit_cat, hit_pop, hit_rand))
    dv, lov, hiv, _ = paired_bootstrap(b, r, np.mean)
    valid = bool(lov > 0)
    d, lo, hi, _ = paired_bootstrap(a, b, np.mean)
    rel = d / b.mean() if b.mean() else 0.0
    ships = bool(valid and rel >= MIN_REL_GAIN and lo > 0)
    out = {"viewers": int(used), "pool": int(in_pool.sum()) if full else POOL, "top_n": TOP_N, "catalog_leader": catalog, "popularity_leader": popular,
           "hit_service_fit": round(float(a.mean()), 4), "hit_catalog": round(float(b.mean()), 4),
           "hit_popularity": round(float(c.mean()), 4), "hit_random": round(float(r.mean()), 4),
           "hit_service_fit_top20": round(float(np.mean(extra[20])), 4) if extra[20] else None,
           "hit_service_fit_top80": round(float(np.mean(extra[80])), 4) if extra[80] else None,
           "validity_baseline_vs_random_ci_low": round(lov, 4), "valid": valid,
           "diff_vs_catalog": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)], "relative_gain": round(rel, 4),
           "min_relative_gain": MIN_REL_GAIN, "ships": ships}
    out_name = "service_fit_full_confirm.json" if full else "service_fit_confirm.json"
    (ROOT / "data" / out_name).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("SHIPS: Your Services shows expected loves." if ships else "DOES NOT SHIP: Your Services shows pick counts only.")


if __name__ == "__main__":
    main()
