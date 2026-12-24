"""Does choosing services by predicted favorites hold more of a viewer's future loves than simple choices?

    python training/confirm_plan.py --data-dir ml-32m

Needs a TMDB key in .streamlit/secrets.toml (streaming availability comes from TMDB / JustWatch).

Setup: the same as training/confirm_service_fit.py. MovieLens 32M 1-in-5 sample and time split, 3,000
held-out viewers (seed 62), 3 random likes each, a pool of the 3,000 most-loved training movies mapped to
where they stream in the US today. The shipped fan ranking ranks the pool for each viewer; each of the top
40 gets its calibrated chance (data/love_chance.json).

The plan picks TWO services (the number most plans keep): the service with the most expected loves among
the top 40, then the service that ADDS the most expected loves not already on the first (overlap counted
once, exactly as the app does).
Truth: the share of the viewer's held-out loves (in the pool, on any service) that the two services carry.

Rules, written before running:
- Baselines: the two biggest catalogs in the pool, and the two most popular services. A random pair is
  reported for validity.
- Validity: the better baseline must beat a random pair (paired-bootstrap lower bound above 0).
- Ships only if the plan's pair carries at least 2% more of the held-out loves (relative) than the BETTER
  of the two baselines AND the paired-bootstrap 95% interval of the difference is above zero.
- If it does not ship, the app shows Your Services as facts only (no plan, no switch suggestions) and the
  README reports the result.
Known limit: availability is today's, while the ratings are older; availability changes over time.

Writes data/plan_confirm.json ("ships": true or false).
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
from benchmark_cf import N_EVAL, load_sample, matrix  # noqa: E402
from evaluate_long_tail import shipped_ranker  # noqa: E402
from train_cf import paired_bootstrap, time_split  # noqa: E402

POOL, TOP_N, K, MIN_REL_GAIN, SEED = 3000, 40, 2, 0.02, 62


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="ml-32m")
    ap.add_argument("--user-sample", type=int, default=5)
    args = ap.parse_args()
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

    keys = {int(i): title_year(int(i)) for i in pool}
    avail = get_watch_availability_batch(tuple(keys.values()), "US") or {}
    names = [n for n in STREAMING_SERVICES if not n.startswith("Free")]
    on = {n: np.array([in_pool[i] and movie_on_services(avail.get(keys[int(i)][0]), [n]) for i in range(n_items)])
          for n in names}
    cat_pair = tuple(sorted(names, key=lambda n: -int(on[n].sum()))[:K])
    pop_pair = tuple(sorted(names, key=lambda n: -float(fans[on[n]].sum()))[:K])
    pairs = list(combinations(names, K))
    print(f"pool {POOL}, biggest catalogs {cat_pair}, most popular {pop_pair}", flush=True)

    tb = train.sort_values("timestamp").groupby("userId")["item"].apply(list)
    te = test.groupby("userId")["item"].apply(set)
    bench = json.loads((ROOT / "data" / "cf_benchmark.json").read_text())
    rank = shipped_ranker(X, float(bench["results"]["item-kNN"]["params"][0]))
    rng = np.random.default_rng(SEED)
    eligible = [u for u in te.index if u in tb.index and len(tb[u]) >= 3]
    viewers = list(rng.choice(eligible, min(len(eligible), 4 * N_EVAL), replace=False))

    def share(pair, loves):
        return sum(1 for i in loves if any(on[n][i] for n in pair)) / len(loves)

    plan_s, cat_s, pop_s, rand_s, used = [], [], [], [], 0
    for u in viewers:
        loves = [i for i in te[u] if in_pool[i] and any(on[n][i] for n in names)]
        if len(loves) < 2:
            continue
        hist = tb[u]
        seeds = np.asarray([hist[i] for i in sorted(rng.choice(len(hist), 3, replace=False))])
        s = np.asarray(rank(seeds), dtype=float)
        s[hist] = -np.inf
        s[~in_pool] = -np.inf
        order = np.argsort(-s[in_pool]); n_pool = int(in_pool.sum())
        ranked = np.flatnonzero(in_pool)[order][:TOP_N]
        ch = {int(i): chance_from_top_pct(100.0 * (k + 1) / n_pool) or 0.0 for k, i in enumerate(ranked)}
        first = max(names, key=lambda n: sum(c for i, c in ch.items() if on[n][i]))
        rest = [n for n in names if n != first]
        second = max(rest, key=lambda n: sum(c for i, c in ch.items() if on[n][i] and not on[first][i]))
        plan_s.append(share((first, second), loves))
        cat_s.append(share(cat_pair, loves))
        pop_s.append(share(pop_pair, loves))
        rand_s.append(float(np.mean([share(p, loves) for p in pairs])))
        used += 1
        if used >= N_EVAL:
            break

    a, b, c, r = (np.asarray(x) for x in (plan_s, cat_s, pop_s, rand_s))
    best_name, best = ("biggest catalogs", b) if b.mean() >= c.mean() else ("most popular", c)
    _dv, lov, _hv, _ = paired_bootstrap(best, r, np.mean)
    valid = bool(lov > 0)
    d, lo, hi, _ = paired_bootstrap(a, best, np.mean)
    rel = d / best.mean() if best.mean() else 0.0
    ships = bool(valid and rel >= MIN_REL_GAIN and lo > 0)
    out = {"viewers": int(used), "pool": POOL, "top_n": TOP_N, "services_in_plan": K,
           "biggest_catalogs": list(cat_pair), "most_popular": list(pop_pair),
           "share_plan": round(float(a.mean()), 4), "share_biggest_catalogs": round(float(b.mean()), 4),
           "share_most_popular": round(float(c.mean()), 4), "share_random_pair": round(float(r.mean()), 4),
           "better_baseline": best_name, "validity_baseline_vs_random_ci_low": round(lov, 4), "valid": valid,
           "diff_vs_better_baseline": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)],
           "relative_gain": round(rel, 4), "min_relative_gain": MIN_REL_GAIN, "ships": ships}
    (ROOT / "data" / "plan_confirm.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("SHIPS: reported in the README as a research finding (the app gives no switching advice)." if ships
          else "DOES NOT SHIP: the README reports the result as is.")


if __name__ == "__main__":
    main()
