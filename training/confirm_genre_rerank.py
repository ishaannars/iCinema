"""Option D: does a light genre re-rank keep accuracy while honoring your Step 2 genre answers?

    python training/confirm_genre_rerank.py --data-dir ml-32m

Same setup as training/confirm_content_answers.py: 3,000 fresh viewers (seed 71), 3 random likes, and a
simulated Step 2 answer (their 2 most-liked genres in past training history). Fans-alone ranking (A) vs the
same ranking re-ranked toward the stated genres (B): score + LAMBDA * (1 if the movie is in a stated genre).
LAMBDA is fixed at 0.05 of the score range, the "light" setting, before running (Steck: calibration can be
improved a lot without degrading accuracy much; extreme calibration costs accuracy).

Rules, written before running:
- Validity: stated genres must carry signal (future loves in stated genres above their share of movies,
  bootstrap lower bound above 0).
- Ships only if NDCG@10 drops less than 2% (non-inferiority: the 95% lower bound of B - A is above -2% of A)
  AND the share of top-10 picks in stated genres rises at least 10 points.
Writes data/genre_rerank_confirm.json ("ships": true or false).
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

SEED, LAMBDA, NONINF, MIN_GENRE_GAIN = 71, 0.05, 0.02, 0.10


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
    rng = np.random.default_rng(SEED)
    eligible = [u for u in te.index if u in tb.index and len(tb[u]) >= 3]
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
        b = s + LAMBDA * span * in_g
        ra, rb = np.argsort(-s)[:FIRST_HIT_DEPTH], np.argsort(-b)[:FIRST_HIT_DEPTH]
        ta, tb10 = ra[:10], rb[:10]
        na.append(metrics(ra, truth)[1]); nb.append(metrics(rb, truth)[1])
        ga.append(in_g[ta].mean()); gb.append(in_g[tb10].mean())
    _, sig_lo, _, _ = paired_bootstrap(np.asarray(sig), np.zeros(len(sig)), np.mean)
    valid = bool(sig_lo > 0)
    d, lo, hi, _ = paired_bootstrap(np.asarray(nb), np.asarray(na), np.mean)
    base = float(np.mean(na))
    gain = float(np.mean(gb) - np.mean(ga))
    ships = bool(valid and lo > -NONINF * base and gain >= MIN_GENRE_GAIN)
    out = {"viewers": len(users), "lambda": LAMBDA, "validity_signal_ci_low": round(sig_lo, 4), "valid": valid,
           "ndcg_fans": round(base, 4), "ndcg_rerank": round(float(np.mean(nb)), 4), "ndcg_diff_ci95": [round(lo, 4), round(hi, 4)],
           "noninferiority_bound": round(-NONINF * base, 4), "genre_share_fans": round(float(np.mean(ga)), 4),
           "genre_share_rerank": round(float(np.mean(gb)), 4), "genre_gain": round(gain, 4), "ships": ships}
    (ROOT / "data" / "genre_rerank_confirm.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("SHIPS: a light genre re-rank can honor your answers in the main rows." if ships
          else "DOES NOT SHIP: your answers keep their own row; main rows stay on the fan ranking.")


if __name__ == "__main__":
    main()
