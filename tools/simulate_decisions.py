"""How fast does iCinema get 100 very different viewers to a movie that fits them? (a simulation, not a user study)

    python tools/simulate_decisions.py            # writes DECISION_SIM.md and data/sim/decisions.json

Each simulated viewer has a hidden taste the app never sees: genres they love, genres they won't watch, an era,
and how mainstream they are. They rate three movies that fit that taste (Step 1), tap their genres in Step 2 when the app lists them, set their services, then use
the Showroom like a person would: read Tonight's Show, then Top Picks, then More to explore, stopping at the first
movie that fits. If nothing fits, they Skip (up to 3 times), and some type a genre in the mood bar.

Fit uses each movie's real MovieLens genres (data/cf_genres.json) and year. A card whose genres are unknown
counts as NOT fitting, so unknowns can only make iCinema look slower.

Baseline (same viewers, same rule): scrolling the most popular movies on the services, the order most apps open
with, until the first fit.

Time model (stated, not measured on people): 3 seconds to read a card, 2 seconds per tap, 4 seconds to type a
search, plus the app's real response time measured here. The output is cards read and estimated seconds;
it is a simulation for finding problems and setting expectations, not evidence of what real people do.
"""
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
os.chdir(ROOT)

READ_S, TAP_S, TYPE_S = 3.0, 2.0, 4.0

LOVES = [("Horror",), ("Romance", "Comedy"), ("Documentary",), ("Animation", "Family"), ("Sci-Fi", "Action"),
         ("Crime", "Thriller"), ("Drama",), ("Musical",), ("War",), ("Western",), ("Fantasy", "Adventure"),
         ("Mystery",), ("Comedy",), ("Film-Noir",), ("Romance", "Drama"), ("Action",), ("Thriller", "Horror"),
         ("Animation",), ("Documentary", "Drama"), ("Sci-Fi",)]
HATES = [(), ("Horror",), ("Romance",), ("Documentary",), ("Animation",)]
ERAS = [("any", 0, 3000), ("classic", 0, 1979), ("80s-90s", 1980, 1999), ("modern", 2000, 3000)]
BANDS = [("mainstream", 0, 600), ("middle", 600, 3000), ("niche", 3000, 9000)]
SERVICES = [[], ["Netflix"], ["Max", "Hulu", "Disney+"], ["Prime Video"]]


def _genres():
    return [set(g.split("|")) if g else set() for g in json.loads((ROOT / "data" / "cf_genres.json").read_text())["genres"]]


def _model():
    import numpy as np
    d = np.load(ROOT / "data" / "cf_knn.npz", allow_pickle=True)
    return d["year"].astype(int), d["popularity"].astype(float), d["title_raw"], d["tmdb_id"].astype(int)


def personas():
    rng = random.Random(42)
    out = []
    for k in range(100):
        love = LOVES[k % len(LOVES)]
        hate = tuple(h for h in HATES[(k // 3) % len(HATES)] if h not in love)
        era = ERAS[(k // 5) % len(ERAS)]
        band = BANDS[(k // 2) % len(BANDS)]
        out.append({"id": k, "love": love, "hate": hate, "era": era[0], "years": era[1:], "band": band[0],
                    "ranks": band[1:], "services": SERVICES[k % len(SERVICES)], "uses_mood": k % 3 == 0,
                    "seed": rng.randrange(10**6)})
    return out


def fits(i, p, G, years):
    if i is None or not G[i]:
        return False
    g = G[i]
    return bool(g & set(p["love"])) and not (g & set(p["hate"])) and p["years"][0] <= years[i] <= p["years"][1]


def run(p, G, years, pop, titles, tmdb):
    from streamlit.testing.v1 import AppTest
    from src.cf_model import _index
    import numpy as np
    order = list(np.argsort(-pop))
    lo, hi = p["ranks"]
    rng = random.Random(p["seed"])
    pool = [i for i in order[lo:hi] if fits(i, p, G, years)]
    if len(pool) < 3:
        pool = [i for i in order if fits(i, p, G, years)][:50]
    if len(pool) < 3:
        return {"persona": p, "skipped": "no movies fit this taste in the data"}
    from src.cf_model import movie_at
    likes = rng.sample(pool, 3)
    like_titles = [movie_at(int(i))["title"] for i in likes]
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    ss = at.session_state
    ss["_storage_hydrated"] = True
    ss["likes"] = set(like_titles)
    # Liking a movie on the shelf or in search saves its details (title, year, TMDB id), as the app does.
    ss["external_movies"] = {movie_at(int(i))["title"]: dict(movie_at(int(i))) for i in likes}
    ss["selection_order"] = like_titles
    ss["streaming_services"] = p["services"]
    from src.recommender import GENRES as STEP2
    ss["genres"] = [g for g in p["love"] if g in STEP2]       # Step 2: the genres they'd tap (if the app lists them)
    if p["era"] == "classic":
        ss["more_of"] = ["Classics"]                          # Step 3: what an older-movies fan would tap
    ss["onboarding_complete"] = True
    ss["screen"] = "showroom"
    app_s, cards, taps, typed, seen = 0.0, 0, 0, 0, set()
    t0 = time.perf_counter(); at.run(); app_s += time.perf_counter() - t0
    errors = [str(e.value)[:160] for e in at.exception]
    picked = None

    def scan():
        nonlocal cards
        s = at.session_state
        slots = dict(s["showroom_slots"]) if "showroom_slots" in s else {}
        payloads = dict(s["showroom_payloads"]) if "showroom_payloads" in s else {}
        rows = {}
        for key, t in slots.items():
            r, _, j = key.rpartition("::")
            rows.setdefault(r, []).append((int(j), t))
        tonight = s["tonight_current"] if "tonight_current" in s else None
        sequence = ([tonight] if tonight else []) + [t for _, t in sorted(rows.get("Top Matches for You", []))]
        sequence += [t for r, v in rows.items() if r != "Top Matches for You" for _, t in sorted(v)]
        for t in sequence:
            if not t or t in seen:
                continue
            seen.add(t)
            cards += 1
            m = (payloads.get(t) or {}).get("movie") or {"title": t}
            if fits(_index(m), p, G, years):
                return t
        return None

    picked = scan()
    if not picked and p["uses_mood"]:
        ss = at.session_state
        # What a person would type: their genres in plain words, plus "classic" if they only watch older movies.
        q = " ".join(g.lower().replace("film-noir", "film noir") for g in p["love"])
        if p["era"] == "classic":
            q = "classic " + q
        elif p["era"] == "80s-90s":
            q = "90s " + q
        ss["mood_active"] = q
        ss["mood_input"] = q
        typed += 1
        taps += 1
        t0 = time.perf_counter(); at.run(); app_s += time.perf_counter() - t0
        errors += [str(e.value)[:160] for e in at.exception]
        picked = scan()
    skips = 0
    while not picked and skips < 3:
        btn = next((b for b in at.button if (b.key or "").startswith("skip_Top Matches for You_0")), None)
        if btn is None:
            break
        t0 = time.perf_counter(); btn.click().run(); app_s += time.perf_counter() - t0
        errors += [str(e.value)[:160] for e in at.exception]
        skips += 1
        taps += 1
        picked = scan()
    est = READ_S * cards + TAP_S * taps + TYPE_S * typed + app_s

    # Baseline: scroll the most popular movies on the services (all paid services if none chosen).
    from src import service_index as six
    if p["services"]:
        idx = (six._load() or ({},))[0]
        on = set().union(*[set(idx.get(s, [])) for s in p["services"]])
    else:
        on = six.any_service_ids()
    base_cards = None
    n = 0
    for i in order:
        if int(tmdb[i]) not in on or int(i) in likes:
            continue
        n += 1
        if fits(i, p, G, years):
            base_cards = n
            break
        if n >= 500:
            break
    return {"persona": p, "likes": like_titles, "picked": picked, "cards": cards, "taps": taps,
            "app_seconds": round(app_s, 2), "est_seconds": round(est, 1), "errors": errors,
            "baseline_cards": base_cards,
            "baseline_seconds": None if base_cards is None else round(READ_S * base_cards, 1)}


def main():
    from simulate_consumers import _no_network_shows
    _no_network_shows()
    G = _genres()
    years, pop, titles, tmdb = _model()
    out = []
    for p in personas():
        r = run(p, G, years, pop, titles, tmdb)
        out.append(r)
        if "skipped" not in r:
            print(f"#{p['id']:>2} {'/'.join(p['love']):<22} {p['era']:<8} {p['band']:<10} "
                  f"{'picked' if r['picked'] else 'no pick'} after {r['cards']} cards, ~{r['est_seconds']}s "
                  f"(popular list: {r['baseline_cards']} cards)", flush=True)
    (ROOT / "data" / "sim").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "sim" / "decisions.json").write_text(json.dumps(out, default=list))
    report(out)


def report(out):
    done = [r for r in out if "skipped" not in r]
    got = [r for r in done if r["picked"]]
    both = [r for r in done if r["picked"] and r["baseline_cards"]]
    med = lambda xs: statistics.median(xs) if xs else None
    lines = ["# Decision simulation (simulated viewers, not a user study)", "",
             f"{len(done)} viewers with very different hidden tastes. Fit = the movie's real MovieLens genres and year.",
             f"Time model: {READ_S:.0f}s per card read, {TAP_S:.0f}s per tap, {TYPE_S:.0f}s to type a search, plus the app's "
             "measured response time.", "",
             f"- Found a movie that fits: {len(got)} of {len(done)} within 3 skips.",
             f"- Median cards read: {med([r['cards'] for r in got])}; median estimated time: "
             f"{med([r['est_seconds'] for r in got])} seconds (app time included: median "
             f"{med([r['app_seconds'] for r in got])} s).",
             f"- Popular-list baseline, same viewers: median {med([r['baseline_cards'] for r in both])} cards, "
             f"{med([r['baseline_seconds'] for r in both])} seconds.",
             f"- iCinema needed fewer cards for {sum(r['cards'] < r['baseline_cards'] for r in both)} of {len(both)}, "
             f"the same for {sum(r['cards'] == r['baseline_cards'] for r in both)}, more for "
             f"{sum(r['cards'] > r['baseline_cards'] for r in both)}.",
             f"- Errors: {sum(1 for r in done if r['errors'])} viewers.", "",
             "## Viewers who didn't find a fit", ""]
    for r in done:
        if not r["picked"]:
            p = r["persona"]
            lines.append(f"- #{p['id']} loves {'/'.join(p['love'])}, avoids {'/'.join(p['hate']) or 'nothing'}, "
                         f"{p['era']}, {p['band']}: read {r['cards']} cards")
    lines += ["", "Simulated viewers can find bugs and estimate speed; only real people can show whether iCinema "
              "saves them time. Compare with the five-person timing test."]
    (ROOT / "DECISION_SIM.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
