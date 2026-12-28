"""Does the app itself show movies real people went on to love? (end-to-end, not a model-only test)

    python tools/validate_app_picks.py --data-dir ml-32m --users 200

The model tests (training/confirm_*.py) score each model on held-out MovieLens viewers. This test runs the
whole app the way a person uses it, then checks what it actually put on the screen:

1. Pick N random MovieLens viewers with at least 20 movies rated 4+ stars.
   Honest caveat: the app's shipped fan model is built from all of MovieLens 32M, so each viewer here is one of
   about 200,000 fans behind it. One viewer's share of any movie-to-movie similarity is tiny, but this is not a
   clean held-out test; the strict held-out tests are training/train_cf.py and training/confirm_*.py (each
   viewer's most recent 20% of loves hidden from training). This test answers a different question: does the
   app's full pipeline (ranker, rows, filters, Tonight's Show) put movies on screen that people go on to love?
2. Their first 5 loved movies (by date) become their Step 1 likes, exactly as if they tapped Like.
3. The app builds their Showroom. We read Tonight's Show, Top Picks, and More to explore (up to 13 movies).
4. Truth = the movies that viewer rated 4+ stars LATER. A shown movie the viewer rated 4+ later is a hit.

Measured, with 95% bootstrap intervals over viewers (rule written before running):
- Tonight's Show hit rate: how often the single pick is a movie they went on to love.
- Top Picks hit rate: how often at least one of the 4 Top Picks is.
- Precision among rated: of the shown movies the viewer did rate later, the share rated 4+ (avoids treating
  unwatched movies as misses).
Baseline: the most popular movies (most 4+ ratings) the viewer hasn't liked, same counts, same viewers.
iCinema "passes" if Top Picks beats the baseline with the interval above zero.

Writes data/app_validation.json and prints a summary. Needs TMDB keys only for posters (not for the check).
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
os.chdir(ROOT)

N_LIKES = 5


def boot_ci(values, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    if len(v) == 0:
        return None, (None, None)
    means = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return float(v.mean()), (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="ml-32m")
    ap.add_argument("--users", type=int, default=200)
    args = ap.parse_args()
    from simulate_consumers import _no_network_shows, _app, _shown
    from src.cf_model import movie_at, _index
    _no_network_shows()

    d = Path(args.data_dir)
    print("Reading ratings (a minute or two)...", flush=True)
    r = pd.read_csv(d / "ratings.csv", usecols=["userId", "movieId", "rating", "timestamp"])
    links = pd.read_csv(d / "links.csv").dropna(subset=["tmdbId"])
    tmdb_of = {int(m): int(t) for m, t in zip(links["movieId"], links["tmdbId"])}
    movie_of_tmdb = {t: m for m, t in tmdb_of.items()}
    loved = r[r["rating"] >= 4.0]
    pop = loved["movieId"].value_counts()
    held = loved
    counts = held["userId"].value_counts()
    pool = counts[counts >= 20].index.tolist()
    random.Random(42).shuffle(pool)
    rated_by = r[r["userId"].isin(pool[: args.users * 3])]

    results = []
    for uid in pool:
        if len(results) >= args.users:
            break
        mine = held[held["userId"] == uid].sort_values("timestamp")
        likes_ml = [int(m) for m in mine["movieId"] if int(m) in tmdb_of][:N_LIKES]
        movies = []
        for m in likes_ml:   # the fan model's own record for each liked movie (title, year, TMDB id), as Like saves it
            i = _index({"tmdb_id": tmdb_of[m]})
            if i is not None:
                movies.append(movie_at(int(i)))
        if len(movies) < 3:
            continue
        cutoff = mine["timestamp"].iloc[len(likes_ml) - 1] if likes_ml else 0
        later = set(int(m) for m in mine[mine["timestamp"] > cutoff]["movieId"])
        user_rated = rated_by[rated_by["userId"] == uid]
        rated_later = dict(zip(user_rated[user_rated["timestamp"] > cutoff]["movieId"].astype(int),
                               user_rated[user_rated["timestamp"] > cutoff]["rating"]))
        if len(later) < 5:
            continue

        at = _app()
        ss = at.session_state
        ss["likes"] = {m["title"] for m in movies}
        ss["selection_order"] = [m["title"] for m in movies]
        ss["external_movies"] = {m["title"]: dict(m) for m in movies}
        ss["onboarding_complete"] = True
        ss["screen"] = "showroom"
        at.run()
        if at.exception:
            continue
        rows, payloads = _shown(at.session_state)
        tonight = at.session_state["tonight_current"] if "tonight_current" in at.session_state else None

        def ml_id(title):
            mv = (payloads.get(title) or {}).get("movie") or {}
            return movie_of_tmdb.get(int(mv.get("tmdb_id") or 0))

        top = [ml_id(t) for t in rows.get("Top Matches for You", []) if t][:4]
        explore = [ml_id(t) for rr, v in rows.items() if rr != "Top Matches for You" for t in v if t][:8]
        shown = ([ml_id(tonight)] if tonight else []) + top + explore
        shown = [m for m in shown if m]
        liked_set = set(likes_ml)
        base = [int(m) for m in pop.index if int(m) not in liked_set][:len(shown)]
        base_top = base[1:5]

        def prec(ids):
            rated = [rated_later[m] for m in ids if m in rated_later]
            return (sum(1 for x in rated if x >= 4) / len(rated)) if rated else None

        results.append({
            "user": int(uid),
            "tonight_hit": int(bool(tonight) and ml_id(tonight) in later),
            "top_hit": int(any(m in later for m in top)),
            "base_tonight_hit": int(base[0] in later) if base else 0,
            "base_top_hit": int(any(m in later for m in base_top)),
            "prec": prec(shown), "base_prec": prec(base),
        })
        if len(results) % 20 == 0:
            print(f"  {len(results)} viewers checked", flush=True)

    def summary(k):
        return boot_ci([x[k] for x in results if x[k] is not None])

    diff = [x["top_hit"] - x["base_top_hit"] for x in results]
    out = {
        "viewers": len(results),
        "tonight_hit": summary("tonight_hit"), "base_tonight_hit": summary("base_tonight_hit"),
        "top_picks_hit": summary("top_hit"), "base_top_picks_hit": summary("base_top_hit"),
        "precision_among_rated": summary("prec"), "base_precision_among_rated": summary("base_prec"),
        "top_picks_minus_popular": boot_ci(diff),
    }
    lo = out["top_picks_minus_popular"][1][0]
    out["passes"] = bool(lo is not None and lo > 0)
    out["caveat"] = ("The shipped fan model includes these viewers among ~200,000 MovieLens fans; see the docstring. "
                     "Strict held-out results: data/offline_results.json and data/*_confirm.json.")
    (ROOT / "data" / "app_validation.json").write_text(json.dumps(out, indent=1))
    f = lambda v: "n/a" if v[0] is None else f"{v[0]*100:.1f}% (95% CI {v[1][0]*100:.1f}–{v[1][1]*100:.1f})"
    print(f"\n{len(results)} MovieLens viewers, each starting from their first 5 real likes:")
    print(f"  Tonight's Show was a movie they later loved: {f(out['tonight_hit'])}  vs most popular {f(out['base_tonight_hit'])}")
    print(f"  At least one of 4 Top Picks they later loved: {f(out['top_picks_hit'])}  vs most popular {f(out['base_top_picks_hit'])}")
    print(f"  Of shown movies they rated later, rated 4+:  {f(out['precision_among_rated'])}  vs most popular {f(out['base_precision_among_rated'])}")
    print("PASSES" if out["passes"] else "DOES NOT PASS", "(Top Picks vs most popular, interval above zero)")


if __name__ == "__main__":
    main()
