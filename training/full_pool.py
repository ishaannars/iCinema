"""The whole-catalog pool for the service tests: every MovieLens movie that streams on a service today.

The original tests ranked a pool of the 3,000 most-loved movies. The app now scores every movie on each
service, so the re-test ranks every MovieLens movie found in data/service_index.json (built by
tools/build_service_index.py), matched by TMDB id through MovieLens links.csv. Availability comes from that
index, so no TMDB lookups are needed during the test.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def full_catalog(data_dir, pos, n_items, names):
    """Returns (in_pool, on): in_pool[i] = movie i streams on at least one of `names`; on[name][i] = it's there."""
    index = json.loads((ROOT / "data" / "service_index.json").read_text())["services"]
    links = pd.read_csv(Path(data_dir) / "links.csv").dropna(subset=["tmdbId"])
    tmdb_of_movie = {int(m): int(t) for m, t in zip(links["movieId"], links["tmdbId"])}
    item_movie = pos.drop_duplicates("item").set_index("item")["movieId"]
    tmdb = np.zeros(n_items, dtype=np.int64)
    for i, m in item_movie.items():
        tmdb[int(i)] = tmdb_of_movie.get(int(m), 0)
    on = {n: np.isin(tmdb, np.fromiter(index.get(n, []), dtype=np.int64)) & (tmdb > 0) for n in names}
    in_pool = np.zeros(n_items, bool)
    for n in names:
        in_pool |= on[n]
    return in_pool, on
