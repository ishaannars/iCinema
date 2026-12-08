"""Option D2: a stronger genre re-rank, with its strength chosen on separate viewers before the test.

    python training/confirm_genre_rerank_v2.py --data-dir ml-32m

Option D (light, 0.05) kept accuracy (NDCG +0.0011) but moved genres only +6.5 pts, short of the 10-pt bar.
On 3,000 validation viewers (seed 72) this tries strengths 0.05, 0.10, 0.20, 0.30, 0.50 and keeps the SMALLEST
that reaches +10 pts genre share with NDCG's lower bound above -2%. It then confirms that one strength on 3,000
fresh viewers (seed 73) with the same rule. If none qualifies on validation, it stops: does not ship.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
from benchmark_cf import N_EVAL, load_sample, matrix  # noqa: E402
from evaluate_long_tail import shipped_ranker  # noqa: E402
from train_cf import FIRST_HIT_DEPTH, metrics, paired_bootstrap, time_split  # noqa: E402

SEEDS, LAMBDAS, NONINF, MIN_GENRE_GAIN = (72, 73), (0.05, 0.10, 0.20, 0.30, 0.50), 0.02, 0.10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="ml-32m")
    ap.add_argument("--user-sample", type=int, default=5)
    args = ap.parse_args()
    pos, n_items = load_sample(args.data_dir, args.user_sample, 20)
    train, test = time_split(pos)
    X = matrix(train, n_items)
    movies = pd.read_csv(Path(args.data_dir) / "movies.csv").set_index("movieId")
    item_movie = pos.drop_duplicates("item").set_index("item")["movieId"]
    genres = [set(str(movies.loc[item_movie[i], "genres"]).split("|")) if i in item_movie.index else set()
              for i in range(n_items)]
    tb = train.sort_values("timestamp").groupby("userId")["item"].apply(list)
    te = test.groupby("userId")["item"].apply(set)
    bench = json.loads((ROOT / "data" / "cf_benchmark.json").read_text())
    rank = shipped_ranker(X, float(bench["results"]["item-kNN"]["params"][0]))
    def run(seed, lam, exclude=()):
        rng = np.random.default_rng(seed)
        eligible = [u for u in te.index if u in tb.index and len(tb[u]) >= 3 and u not in exclude]
        users = list(rng.choice(eligible, min(N_EVAL, len(eligible)), replace=False))
        na, nb, ga, gb, sig = [], [], [], [], []
        for u in users:
            hist, truth = tb[u], te[u]
            counts = {}
            for i in hist:
                for g in genres[i]:
                    counts[g] = counts.get(g, 0) + 1
            stated = {g for g, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:2]}
            in_g = np.array([bool(genres[i] & stated) for i in range(n_items)])
            sig.append(np.mean([in_g[i] for i in truth]) - in_g.mean())
            seeds = np.asarray([hist[i] for i in sorted(rng.choice(len(hist), 3, replace=False))])
            s = np.asarray(rank(seeds), dtype=float)
            s[hist] = -np.inf
            finite = s[np.isfinite(s)]
            span = float(finite.max() - finite.min()) if len(finite) else 1.0
            b = s + lam * span * in_g
            ra, rb = np.argsort(-s)[:FIRST_HIT_DEPTH], np.argsort(-b)[:FIRST_HIT_DEPTH]
            na.append(metrics(ra, truth)[1]); nb.append(metrics(rb, truth)[1])
            ga.append(in_g[ra[:10]].mean()); gb.append(in_g[rb[:10]].mean())
        _, sig_lo, _, _ = paired_bootstrap(np.asarray(sig), np.zeros(len(sig)), np.mean)
        d, lo, hi, _ = paired_bootstrap(np.asarray(nb), np.asarray(na), np.mean)
        base = float(np.mean(na)); gain = float(np.mean(gb) - np.mean(ga))
        ok = bool(sig_lo > 0 and lo > -NONINF * base and gain >= MIN_GENRE_GAIN)
        return {"lambda": lam, "viewers": len(users), "validity_signal_ci_low": round(sig_lo, 4), "ndcg_fans": round(base, 4),
                "ndcg_rerank": round(float(np.mean(nb)), 4), "ndcg_diff_ci95": [round(lo, 4), round(hi, 4)],
                "noninferiority_bound": round(-NONINF * base, 4), "genre_share_fans": round(float(np.mean(ga)), 4),
                "genre_share_rerank": round(float(np.mean(gb)), 4), "genre_gain": round(gain, 4), "passes": ok}, set(users)

    validation, chosen, used = [], None, set()
    for lam in LAMBDAS:
        r, used = run(SEEDS[0], lam)
        validation.append(r)
        print(json.dumps(r), flush=True)
        if r["passes"]:
            chosen = lam
            break
    test = run(SEEDS[1], chosen, exclude=used)[0] if chosen is not None else None
    ships = bool(test and test["passes"])
    out = {"question": "stronger genre re-rank, strength chosen on validation viewers", "validation": validation,
           "chosen_lambda": chosen, "test": test, "ships": ships}
    (ROOT / "data" / "genre_rerank_v2_confirm.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(f"SHIPS: a genre re-rank at strength {chosen} honors your answers in the main rows." if ships
          else "DOES NOT SHIP: your answers keep their own row; main rows stay on the fan ranking.")


if __name__ == "__main__":
    main()
