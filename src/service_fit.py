"""Service fit: which streaming services carry the movies you'd most likely love.

For each service, add up your calibrated chance of loving each of your top picks that streams there.
Because the chances are calibrated (training/evaluate_love_and_learning.py), the sum is the expected
number of loved movies on that service. It predicts loving, not watching, and is worded that way.

It counts as a model only if training/confirm_service_fit.py passed (data/service_fit_confirm.json).
Until then the Profile shows plain counts of your top picks on each service, with no expected numbers.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOP_N = 40


def passed():
    try:
        return bool(json.loads((ROOT / "data" / "service_fit_confirm.json").read_text()).get("ships"))
    except Exception:
        return False


def chance_from_top_pct(top_pct):
    """Unrounded calibrated chance (0-1) for a pick ranked in the top top_pct% for this viewer, or None."""
    from src import love
    t = love._table()
    if t is None or not isinstance(top_pct, (int, float)):
        return None
    return float(np.interp(float(top_pct), t[0], t[1]))


def fit(picks, availability, services, on_service):
    """picks: [(title, chance or None)] best first; availability: title -> provider dict;
    services: the service names to score; on_service(avail, name) -> bool.
    Returns [(service, expected_loves or None, pick_count)] sorted by expected loves, then count."""
    out = []
    for name in services:
        here = [(t, c) for t, c in picks[:TOP_N] if on_service(availability.get(t), name)]
        chances = [c for _, c in here if isinstance(c, (int, float))]
        expected = round(sum(chances), 1) if chances else None
        out.append((name, expected, len(here)))
    return sorted(out, key=lambda r: (r[1] or 0.0, r[2]), reverse=True)


def full_catalog_passed():
    """Your Services scores the whole catalog only if training/confirm_service_fit.py --pool all shipped."""
    try:
        path = Path(__file__).resolve().parent.parent / "data" / "service_fit_full_confirm.json"
        return bool(json.loads(path.read_text()).get("ships"))
    except Exception:
        return False


def full_catalog_picks(taste, n=120):
    """The viewer's top n movies among EVERY movie on a paid service (the setup of the whole-catalog re-test):
    the fan ranking over the full catalog, kept only where a service carries the movie. Returns
    [(movie, top_pct)], best first, where top_pct = rank / movies on a service (what the love table reads)."""
    from src import service_index as six
    from src.cf_model import movie_at
    if taste is None or not six.available():
        return []
    on_any = six.any_service_ids()
    s = np.asarray(taste.scores)
    order = np.argsort(-s)
    out, n_pool = [], 0
    for i in order:
        m = movie_at(int(i))
        if not m or int(m.get("tmdb_id") or 0) not in on_any:
            continue
        n_pool += 1
        if s[i] > 0 and len(out) < n:
            out.append((m, n_pool))
    return [(m, 100.0 * k / max(n_pool, 1)) for m, k in out]
