"""Your Best Plan: which mix of services gives you the most of your top matches for what you pay.

Not used by the app (iCinema gives no switching advice); kept for the separate streaming-plan idea.

An exact search (every combination of the paid services, at most 2^8 = 256), not a guess. Inputs are your
top matches (from the tested ranking), where each one streams, and each service's price (yours, or the dated
starting price). Two plans can come out:
  - "More for the same money": the mix with the most of your matches that costs no more than you pay now.
  - "Same movies for less": the cheapest mix that keeps every match you can watch now (or, if none is cheaper,
    the cheapest that keeps at least 90% of them, said plainly).
A plan is only shown if it is a real improvement (2+ more matches, or $1+ a month less).
"""
from itertools import combinations


def _cover(combo, titles_on):
    out = set()
    for s in combo:
        out |= titles_on.get(s, set())
    return out


def best_plans(titles_on, price, current, min_more=2, min_save=1.0, keep_share=0.9):
    """titles_on: {service: set(titles)}; price: {service: monthly $}; current: services you have now.
    Returns up to two plans, each {"kind", "services", "matches", "cost", "more", "save"}."""
    paid = [s for s in titles_on if price.get(s) is not None]
    cur = [s for s in current if s in titles_on]
    cov0 = len(_cover(cur, titles_on))
    cost0 = round(sum(price.get(s) or 0 for s in cur), 2)
    combos = [c for r in range(1, len(paid) + 1) for c in combinations(paid, r)]
    scored = [(c, len(_cover(c, titles_on)), round(sum(price[s] for s in c), 2)) for c in combos]
    plans = []
    # More for the same money.
    same = [x for x in scored if x[2] <= cost0 + 0.005]
    if same and cur:
        c, n, cost = max(same, key=lambda x: (x[1], -x[2], -len(x[0])))
        if n >= cov0 + min_more and set(c) != set(cur):
            plans.append({"kind": "more", "services": list(c), "matches": n, "cost": cost, "more": n - cov0,
                          "save": round(cost0 - cost, 2)})
    # Same movies for less (or, if none, nearly the same).
    if cur and cov0:
        keep_all = [x for x in scored if x[1] >= cov0 and x[2] <= cost0 - min_save]
        pool = keep_all or [x for x in scored if x[1] >= keep_share * cov0 and x[2] <= cost0 - min_save]
        if pool:
            c, n, cost = min(pool, key=lambda x: (x[2], -x[1]))
            if set(c) != set(cur):
                plans.append({"kind": "less", "services": list(c), "matches": n, "cost": cost, "more": n - cov0,
                              "save": round(cost0 - cost, 2)})
    return plans, cov0, cost0
