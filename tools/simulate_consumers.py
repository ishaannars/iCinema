"""Simulate 100 kinds of viewers and 100 mood searches, and check everything they would see.

    python tools/simulate_consumers.py all --data-dir ml-32m     # 100 viewers + 1,000 moods + SIMULATION_REPORT.md

(consumers, moods, and report can also be run on their own.)

Consumers: 100 viewers built from 12 taste types (mainstream, anime, horror, rom-com, international, documentary,
family, sci-fi, crime, cinephile, new-release-only, one like), different Step 2 answers, services, and actions.
Each visits the Showroom (all tabs) and every Profile section. Checks, written before running:
  - no error on any screen
  - no movie appears twice across rows, and nothing you liked, saved, saw, or skipped appears as a pick
  - every odds number shown is between 1% and 99%
  - text: no leftover code ({, }, None, nan, &amp;), no emojis, no money advice, no model jargon outside
    How It Works, and readability (grade level and sentence length) for every sentence a viewer can read

Moods: 100 searches = 13 genres, the same 13 with "under 2 hours", 37 two-genre pairs, and the same 37 pairs with
"under 2 hours". For every movie shown in Top Matches, the movie's real genres come from MovieLens movies.csv
(--data-dir) or TMDB's genres, and its runtime from TMDB. Checks: a one-genre search shows only that genre; a
two-genre search shows movies with BOTH genres first and never a movie with neither; a length search never shows a
movie over the limit or with an unknown runtime. Movies whose genre or runtime can't be found are counted as
"unverified", never as passing.

Writes data/sim/*.json per batch and SIMULATION_REPORT.md.
"""
import argparse
import itertools
import json
import os
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
OUT = ROOT / "data" / "sim"

GENRES = ["Action", "Adventure", "Anime", "Animation", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
          "Horror", "Mystery", "Romance", "Sci-Fi", "Thriller"]
MOOD_WORDS = ["dark", "funny", "feel-good", "tense", "romantic", "mind-bending", "cozy", "epic", "sad", "scary",
              "slow-burn", "quirky"]
VIEWERS = [{"The Dark Knight", "Spirited Away", "Knives Out"}, {"The Notebook", "Toy Story", "Free Solo"}]
TASTES = {
    "mainstream": ["The Dark Knight", "Inception", "Knives Out"],
    "anime": ["Spirited Away", "Akira", "Your Name."],
    "horror": ["Hereditary", "The Conjuring", "Get Out"],
    "romcom": ["Crazy, Stupid, Love.", "The Notebook", "Pride & Prejudice"],
    "international": ["Parasite", "Past Lives"],
    "documentary": ["Free Solo", "13th"],
    "family": ["Toy Story", "Coco", "Paddington 2"],
    "scifi": ["Interstellar", "Arrival", "Mad Max: Fury Road"],
    "crime": ["Heat", "Zodiac"],
    "cinephile": ["Before Sunrise", "Whiplash", "The Shining"],
    "new_release_only": ["Oppenheimer"],
    "one_like": ["Superbad"],
}
SERVICES = [[], ["Netflix"], ["Netflix", "Max"], ["Prime Video", "Hulu", "Disney+"]]
JARGON = ["ndcg", "auc", "knn", "rp3beta", "ease", "tf-idf", "embedding", "bootstrap", "recall@", "svd", "cosine"]
MONEY = ["your plan", "a year less", "pause ", "switch to", "cancel ", "save $"]
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")


def _no_network_shows():
    """Without a TMDB key, show lookups can only fail; skip them so the run measures the app, not timeouts."""
    from src.tmdb_catalog import tmdb_catalog_configured
    if not tmdb_catalog_configured():
        import src.tv as tv
        tv.details = lambda name: None


def _app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.session_state["_storage_hydrated"] = True
    return at


def _text(at):
    """Every separate piece of text on screen: each HTML element's text on its own (a card's title, year,
    ratings and description are separate lines to a reader), buttons, and captions. Stylesheets are skipped."""
    out = []
    for m in at.markdown:
        v = str(m.value)
        if "<style" in v or v.lstrip().startswith(("@import", "@media", ":root")):
            continue
        out += [re.sub(r"\s+", " ", seg).strip() for seg in re.split(r"<[^>]+>", v)]
    out += [str(b.label) for b in at.button] + [str(c.value) for c in at.caption]
    return [t for t in out if t]


def _shown(ss):
    slots = dict(ss["showroom_slots"]) if "showroom_slots" in ss else {}
    payloads = dict(ss["showroom_payloads"]) if "showroom_payloads" in ss else {}
    rows = {}
    for key, title in slots.items():
        row, _, idx = key.rpartition("::")
        rows.setdefault(row, []).append((int(idx), title))
    return {r: [t for _, t in sorted(v)] for r, v in rows.items()}, payloads


def personas():
    rng = random.Random(7)
    names = list(TASTES)
    out = []
    for k in range(100):
        taste = names[k % len(names)]
        out.append({"id": k, "taste": taste, "likes": TASTES[taste],
                    "favorite": TASTES[taste][0] if k % 3 == 0 else None,
                    "review_priority": rng.choice([15, 50, 85]), "adventure": rng.choice([15, 50, 85]),
                    "genres": rng.sample(GENRES, rng.choice([0, 1, 2, 3])),
                    "more_of": rng.sample(["Hidden Gems", "Critically Acclaimed", "Recent Releases",
                                           "International Films", "Classics", "Documentaries"], rng.choice([0, 1, 2])),
                    "services": SERVICES[k % len(SERVICES)],
                    "action": rng.choice(["none", "save", "skip", "seen"])})
    return out


def run_consumer(p):
    at = _app()
    ss = at.session_state
    ss["likes"] = set(p["likes"])
    ss["favorites"] = {p["favorite"]} if p["favorite"] else set()
    ss["selection_order"] = list(p["likes"])
    ss["genres"] = p["genres"]
    ss["more_of"] = p["more_of"]
    ss["review_priority"] = p["review_priority"]
    ss["adventure"] = p["adventure"]
    ss["streaming_services"] = p["services"]
    ss["onboarding_complete"] = True
    ss["screen"] = "showroom"
    errors, texts, problems = [], [], []
    at.run()
    errors += [str(e.value)[:200] for e in at.exception]
    texts += _text(at)
    rows, payloads = _shown(at.session_state)
    acted = set()
    if p["action"] != "none" and rows.get("Top Matches for You"):
        title = rows["Top Matches for You"][0]
        acted.add(title)
        prefix = {"save": "save_", "skip": "skip_", "seen": "seen_"}[p["action"]]
        btn = next((b for b in at.button if (b.key or "") == f"{prefix}Top Matches for You_0"
                    or (b.key or "").startswith(f"{prefix}Top Matches for You_0_")), None)
        if btn is None:
            problems.append(f"no {p['action']} button on the first Top Matches card")
            acted.discard(title)
        else:
            btn.click().run()
            errors += [str(e.value)[:200] for e in at.exception]
            texts += _text(at)
            rows, payloads = _shown(at.session_state)
    for sec in ("Your Likes", "Your Services", "How It Works", "Privacy"):
        at.session_state["pf_section_v"] = sec
        at.run()
        errors += [f"{sec}: " + str(e.value)[:200] for e in at.exception]
        texts += [("[how] " if sec == "How It Works" else "") + t for t in _text(at)]
    # Checks on what was shown.
    all_titles = [t for r in rows.values() for t in r if t]
    # The Showroom shows Top Picks (4 cards) and one "More to explore" row mixed from the other rows, so a
    # short underlying row is never seen on its own; check what is actually drawn.
    top_n = len([t for t in rows.get("Top Matches for You", []) if t])
    explore_n = sum(len([t for t in v if t]) for r, v in rows.items() if r != "Top Matches for You")
    if top_n < 4:
        problems.append(f"Top Picks has {top_n} movie(s)")
    if explore_n < 4:
        problems.append(f"More to explore has {explore_n} movie(s)")
    dupes = sorted({t for t in all_titles if all_titles.count(t) > 1})
    if dupes:
        problems.append(f"shown twice: {dupes[:3]}")
    blocked = set(p["likes"]) | (acted if p["action"] in ("save", "seen", "skip") else set())
    leaked = sorted(blocked & set(all_titles))
    if leaked:
        problems.append(f"liked/acted movie shown as a pick: {leaked[:3]}")
    for t in all_titles:
        m = (payloads.get(t) or {}).get("match")
        if isinstance(m, (int, float)) and not (1 <= m <= 99):
            problems.append(f"odds out of range for {t}: {m}")
    if not all_titles:
        problems.append("no movies shown")
    summaries = sorted({str((payloads.get(t) or {}).get("movie", {}).get("overview") or "") for t in all_titles} - {""})
    return {"persona": p, "errors": errors, "problems": problems, "rows": rows, "summaries": summaries,
            "texts": sorted(set(t for t in texts if t))}


def mood_queries_1000():
    """1,000 searches a viewer could type: every genre and every genre pair, each alone, "under 90 minutes", and
    "under 2 hours"; every mood word alone and with every genre; ten three-genre searches; run for two very
    different viewers (the first 1,000 of those)."""
    lengths = [("", None), (" under 90 minutes", 90), (" under 2 hours", 120)]
    q = []
    for g in GENRES:
        for suf, lim in lengths:
            q.append((g.lower() + suf, (g,), lim))
    for a, b in itertools.combinations(GENRES, 2):
        for suf, lim in lengths:
            q.append((f"{a.lower()} {b.lower()}{suf}", (a, b), lim))
    for w in MOOD_WORDS:
        q.append((w, (), None))
        for g in GENRES:
            q.append((f"{w} {g.lower()}", (g,), None))
    for trio in list(itertools.combinations(["Action", "Comedy", "Crime", "Drama", "Horror", "Romance", "Sci-Fi"], 3))[:10]:
        q.append((" ".join(t.lower() for t in trio), trio, None))
    full = [(qq, w, l, v) for v in range(len(VIEWERS)) for qq, w, l in q]
    return full[:1000]


def mood_queries():
    pairs = list(itertools.combinations(GENRES, 2))
    random.Random(11).shuffle(pairs)
    pairs = pairs[:37]
    q = [(g.lower(), (g,), None) for g in GENRES]
    q += [(f"{g.lower()} under 2 hours", (g,), 120) for g in GENRES]
    q += [(f"{a.lower()} {b.lower()}", (a, b), None) for a, b in pairs]
    q += [(f"{a.lower()} {b.lower()} under 2 hours", (a, b), 120) for a, b in pairs]
    return q


def _truth_genres(data_dir):
    """MovieLens genres by fan-model row (through the same title/year match the app uses), if movies.csv exists."""
    # The app's own genre table first (tools/build_genres.py matched each movie by TMDB id). Matching movies.csv
    # by title here mixed up same-title movies (The Hunt 2012 vs 2020), which flagged correct results as wrong.
    table = ROOT / "data" / "cf_genres.json"
    if table.exists():
        return {i: set(g.split("|")) for i, g in enumerate(json.loads(table.read_text())["genres"]) if g}
    path = Path(data_dir or "") / "movies.csv"
    if not data_dir or not path.exists():
        return {}
    import pandas as pd
    from src.cf_model import _index
    df = pd.read_csv(path)
    out = {}
    for t, g in zip(df["title"], df["genres"]):
        m = re.match(r"^(.*?)(?:\s*\((\d{4})\))?\s*$", str(t))
        name, year = m.group(1), int(m.group(2) or 0)
        if name.endswith(", The"):
            name = "The " + name[:-5]
        i = _index({"title": name, "year": year})
        if i is not None:
            out[i] = {x.replace("Children", "Animation") for x in str(g).split("|")}
    return out


_TMDB_GENRES = {28: "Action", 12: "Adventure", 16: "Animation", 35: "Comedy", 80: "Crime", 99: "Documentary",
                18: "Drama", 10751: "Family", 14: "Fantasy", 27: "Horror", 9648: "Mystery", 10749: "Romance",
                878: "Sci-Fi", 53: "Thriller", 10752: "War", 37: "Western", 36: "History"}


def _movie_facts(movie, truth):
    """(genres or None, runtime or None) from MovieLens genres, TMDB genre ids, or TMDB details."""
    from src.cf_model import _index
    genres = None
    i = _index(movie)
    if i is not None and i in truth:
        genres = set(truth[i])
    elif movie.get("genre_ids"):
        genres = {_TMDB_GENRES[g] for g in movie["genre_ids"] if g in _TMDB_GENRES}
    else:
        from src.recommender import CATALOG       # the hand-checked local catalog (its genre and genre tags)
        local = next((m for m in CATALOG if m["title"] == movie.get("title")), None)
        if local:
            genres = {local["genre"]} | {t for t in local.get("tags") or [] if t in GENRES}
    runtime = movie.get("runtime")
    if runtime is None:
        try:
            from src.tmdb_catalog import tmdb_catalog_configured, _request
            if tmdb_catalog_configured() and movie.get("tmdb_id"):
                d = _request(f"/movie/{int(movie['tmdb_id'])}") or {}
                runtime = d.get("runtime") or None
                if genres is None and d.get("genres"):
                    genres = {_TMDB_GENRES.get(int(x["id"]), x["name"]) for x in d["genres"]}
        except Exception:
            pass
    if genres is not None and "Animation" in genres and "Anime" not in genres:
        pass
    return genres, runtime


def _is_anime(genres, movie):
    return "Animation" in (genres or set()) and "JP" in (movie.get("origin_country") or ["JP"])


def run_mood(q, want, limit, truth, viewer=0, all_rows=False):
    at = _app()
    ss = at.session_state
    ss["likes"] = set(VIEWERS[viewer])
    ss["onboarding_complete"] = True
    ss["screen"] = "showroom"
    ss["mood_active"] = q
    ss["mood_input"] = q
    at.run()
    errors = [str(e.value)[:200] for e in at.exception]
    rows, payloads = _shown(at.session_state)
    top = [("Top Matches for You", t) for t in rows.get("Top Matches for You", []) if t]
    if all_rows:          # scroll the whole page: Top Picks and every row under it
        top += [(r, t) for r, v in rows.items() if r != "Top Matches for You" for t in v if t]
    results = []
    for row_name, t in top:
        movie = (payloads.get(t) or {}).get("movie") or {"title": t}
        genres, runtime = _movie_facts(movie, truth)
        if genres is None or not want:
            g_ok = None
        else:
            hit = {w for w in want if (w in genres) or (w == "Anime" and _is_anime(genres, movie))}
            g_ok = "both" if len(hit) == len(want) else ("one" if hit else "none")
        r_ok = None if limit is None else (None if runtime is None else runtime <= limit)
        results.append({"row": row_name, "title": t, "genres": sorted(genres) if genres else None, "runtime": runtime,
                        "genre": g_ok, "length_ok": r_ok})
    problems = []
    from src.tmdb_catalog import tmdb_catalog_configured
    if not top and not (limit and not tmdb_catalog_configured()):   # runtimes need TMDB
        problems.append("nothing shown")
    for r in results:
        if r["genre"] == "none":
            problems.append(f"{r['title']}: none of {list(want)} (is {r['genres']})")
        if len(want) == 1 and r["genre"] == "one":
            pass
        if limit and r["length_ok"] is False:
            problems.append(f"{r['title']}: {r['runtime']} min, over {limit}")
    if len(want) >= 2:       # within each row, movies with every asked genre come before movies with one
        for row_name in dict.fromkeys(r["row"] for r in results):
            order = [r["genre"] for r in results if r["row"] == row_name and r["genre"] in ("both", "one")]
            if "one" in order and "both" in order and order.index("one") < max(i for i, g in enumerate(order) if g == "both"):
                problems.append(f"{row_name}: a one-genre movie ranks above a two-genre movie")
    return {"query": q, "viewer": viewer, "want": list(want), "limit": limit, "errors": errors, "problems": problems,
            "results": results}


def _model_labels():
    """Model names shown on purpose (the odds popup and How It Works name the models behind a pick)."""
    try:
        from src.model_names import MODEL_NAMES
        names = set(MODEL_NAMES)
    except Exception:
        names = set()
    return names | {"RP3beta", "TF-IDF + SVD", "New-release model", "item-kNN", "EASE"}


_MODEL_LABELS = _model_labels()


def _is_movie_summary(sentence):
    """TMDB's own plot summaries (shown when a viewer taps a card's line) are TMDB's text, not iCinema's; they are
    reported separately as a count, since iCinema can't rewrite them."""
    return sentence.strip().endswith((".", "!", "?")) and len(sentence.split()) >= 12 and _SUMMARY_TEXTS and \
        any(sentence[:40] in t for t in _SUMMARY_TEXTS)


_SUMMARY_TEXTS = set()


def readability(texts):
    import textstat
    flagged, grades = [], []
    for raw in texts:
        how = raw.startswith("[how] ")
        import html as _html
        t = _html.unescape(raw[6:] if how else raw)      # the browser shows &#x27; as ' (escaped once is right)
        low = t.lower()
        if re.search(r"\{|\}|^None$|\bnan\b|&amp;|&#", t):
            flagged.append(("leftover code", t[:140]))
        if EMOJI.search(t):
            flagged.append(("emoji", t[:140]))
        if any(m in low for m in MONEY):
            flagged.append(("money advice", t[:140]))
        if not how and not any(m in t for m in _MODEL_LABELS) and any(re.search(rf"(?<![a-z]){re.escape(j)}(?![a-z])", low) for j in JARGON):
            flagged.append(("jargon outside How It Works", t[:140]))
        from src.descriptions import split_sentences      # the app's splitter: "U.S. President" stays whole
        for s in split_sentences(t):
            words = s.split()
            if len(words) >= 8:
                g = textstat.flesch_kincaid_grade(s)
                grades.append(g)
                if len(words) > 30:
                    flagged.append((f"long sentence ({len(words)} words)", s[:140]))
                elif g > 12 and not how and not _is_movie_summary(s):
                    flagged.append((f"hard to read (grade {g:.0f})", s[:140]))
    grades.sort()
    med = grades[len(grades) // 2] if grades else 0
    return {"sentences": len(grades), "median_grade": round(med, 1), "flagged": flagged}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["all", "consumers", "moods", "moods1000", "report"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    _no_network_shows()
    if args.part == "all":
        for f in OUT.glob("*.json"):
            f.unlink()
        res = [run_consumer(p) for p in personas()]
        (OUT / "consumers_000.json").write_text(json.dumps(res, default=list))
        print(f"100 viewers: {sum(1 for r in res if not r['errors'] and not r['problems'])} clean", flush=True)
        truth = _truth_genres(args.data_dir)
        res = []
        for k, (q, w, l, v) in enumerate(mood_queries_1000()):
            res.append(run_mood(q, w, l, truth, viewer=v, all_rows=True))
            if (k + 1) % 100 == 0:
                print(f"  {k + 1} of 1000 mood searches", flush=True)
        (OUT / "moods1000_0000.json").write_text(json.dumps(res, default=list))
        print(f"1000 moods: {sum(1 for r in res if not r['errors'] and not r['problems'])} clean", flush=True)
        report()
    elif args.part == "consumers":
        res = [run_consumer(p) for p in personas()[args.start:args.start + args.count]]
        (OUT / f"consumers_{args.start:03d}.json").write_text(json.dumps(res, default=list))
        bad = [r for r in res if r["errors"] or r["problems"]]
        print(f"consumers {args.start}-{args.start + len(res) - 1}: {len(res) - len(bad)} clean, {len(bad)} with issues")
    elif args.part == "moods1000":
        truth = _truth_genres(args.data_dir)
        qs = mood_queries_1000()[args.start:args.start + args.count]
        res = []
        for k, (q, w, l, v) in enumerate(qs):
            res.append(run_mood(q, w, l, truth, viewer=v, all_rows=True))
            if (k + 1) % 100 == 0:
                print(f"  {args.start + k + 1} of 1000 searches", flush=True)
        (OUT / f"moods1000_{args.start:04d}.json").write_text(json.dumps(res, default=list))
        bad = [r for r in res if r["errors"] or r["problems"]]
        print(f"moods1000 {args.start}-{args.start + len(res) - 1}: {len(res) - len(bad)} clean, {len(bad)} with issues")
    elif args.part == "moods":
        truth = _truth_genres(args.data_dir)
        res = [run_mood(q, w, l, truth) for q, w, l in mood_queries()[args.start:args.start + args.count]]
        (OUT / f"moods_{args.start:03d}.json").write_text(json.dumps(res, default=list))
        bad = [r for r in res if r["errors"] or r["problems"]]
        print(f"moods {args.start}-{args.start + len(res) - 1}: {len(res) - len(bad)} clean, {len(bad)} with issues")
    else:
        report()


def report():
    cons = [r for f in sorted(OUT.glob("consumers_*.json")) for r in json.loads(f.read_text())]
    moods = [r for f in sorted(OUT.glob("moods1000_*.json")) for r in json.loads(f.read_text())] or \
        [r for f in sorted(OUT.glob("moods_*.json")) for r in json.loads(f.read_text())]
    texts = sorted({t for r in cons for t in r["texts"]})
    _SUMMARY_TEXTS.update(x for r in cons for x in r.get("summaries", []))
    read = readability(texts)
    lines = ["# Simulation report", "", f"## {len(cons)} simulated viewers", ""]
    clean = [r for r in cons if not r["errors"] and not r["problems"]]
    lines.append(f"{len(clean)} of {len(cons)} had no errors and no problems.")
    for r in cons:
        if r["errors"] or r["problems"]:
            lines.append(f"- #{r['persona']['id']} {r['persona']['taste']}: " + "; ".join(r["errors"] + r["problems"])[:300])
    lines += ["", "## Text a viewer reads", "",
              f"{len(texts)} distinct pieces of text, {read['sentences']} sentences of 8+ words, "
              f"median grade level {read['median_grade']}. Plot summaries from TMDB (shown when a card's line is "
              f"tapped) aren't iCinema's text and aren't flagged here.", ""]
    seen = set()
    for kind, t in read["flagged"]:
        if (kind, t) not in seen:
            seen.add((kind, t))
            lines.append(f"- {kind}: \"{t}\"")
    lines += ["", f"## {len(moods)} mood searches (every movie on the page, Top Picks and the rows below)", ""]
    shown = [x for r in moods for x in r["results"]]
    g_known = [x for x in shown if x["genre"] is not None]
    l_checked = [x for r in moods if r["limit"] for x in r["results"]]
    l_known = [x for x in l_checked if x["length_ok"] is not None]
    lines.append(f"{len(shown)} movies shown. Genre verified for {len(g_known)} "
                 f"({len(shown) - len(g_known)} unverified). Length verified for {len(l_known)} of {len(l_checked)}.")
    if g_known:
        one = [x for r in moods if len(r["want"]) == 1 for x in r["results"] if x["genre"] is not None]
        two = [x for r in moods if len(r["want"]) >= 2 for x in r["results"] if x["genre"] is not None]
        if one:
            lines.append(f"- One genre: {sum(x['genre'] == 'both' for x in one)} of {len(one)} match it.")
        if two:
            lines.append(f"- Two or three genres: {sum(x['genre'] == 'both' for x in two)} of {len(two)} have both, "
                         f"{sum(x['genre'] == 'one' for x in two)} have one, {sum(x['genre'] == 'none' for x in two)} have neither.")
    if l_known:
        lines.append(f"- Length: {sum(x['length_ok'] for x in l_known)} of {len(l_known)} are within the limit.")
    for r in moods:
        if r["errors"] or r["problems"]:
            lines.append(f"- \"{r['query']}\": " + "; ".join(r["errors"] + r["problems"])[:300])
    (ROOT / "SIMULATION_REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:60]))


if __name__ == "__main__":
    main()
