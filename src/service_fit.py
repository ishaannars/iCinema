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
