"""Save each fan-model movie's real genres (MovieLens movies.csv) for the mood bar's genre words.

    python tools/build_genres.py --data-dir ml-32m

Fans rarely tag a movie "drama" or "action", so genre words matched on fan tags alone let "action fantasy" show
Under Siege 2. With this file the mood bar uses each movie's listed genres for genre words: one genre shows only
that genre; two genres show movies with both first, then one, never neither. Anime stays on fan tags
(MovieLens has no Anime genre). Matching is the same as training/fetch_wikidata.py: TMDB id through links.csv,
else title and year. Writes data/cf_genres.json (one "Action|Drama" string per row of data/cf_knn.npz).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from train_cf import normalize_title  # noqa: E402

RENAME = {"Science Fiction": "Sci-Fi", "Children": "Family", "(no genres listed)": ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="ml-32m")
    args = ap.parse_args()
    knn = np.load(ROOT / "data" / "cf_knn.npz")
    movies = pd.read_csv(Path(args.data_dir) / "movies.csv")
    links = pd.read_csv(Path(args.data_dir) / "links.csv")
    tmdb_of = {int(m): int(t) for m, t in zip(links["movieId"], links["tmdbId"]) if pd.notna(t)}
    by_tmdb = {int(t): i for i, t in enumerate(knn["tmdb_id"]) if t > 0}
    by_title = {}
    for i, (t, y) in enumerate(zip(knn["norm_title"], knn["year"])):
        by_title.setdefault((str(t), int(y)), i)
    out = [""] * len(knn["tmdb_id"])
    for mid, title, genres in zip(movies["movieId"], movies["title"], movies["genres"]):
        i = by_tmdb.get(tmdb_of.get(int(mid), -1))
        if i is None:
            t, y = normalize_title(title)
            i = by_title.get((t, y or 0))
        if i is not None and not out[i]:
            out[i] = "|".join(g for g in (RENAME.get(x, x) for x in str(genres).split("|")) if g)
    (ROOT / "data" / "cf_genres.json").write_text(json.dumps({"source": "MovieLens movies.csv", "genres": out}))
    print(f"Saved data/cf_genres.json: genres for {sum(1 for g in out if g):,} of {len(out):,} movies")


if __name__ == "__main__":
    main()
