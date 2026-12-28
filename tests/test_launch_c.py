"""launch-c: whole-catalog Your Services picks (gated by their own test), the whole-catalog test pool,
recent-movie placement through Wikidata only, and the stylesheet pruner never dropping live rules."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))


def test_full_catalog_picks_keep_only_movies_on_a_service(monkeypatch):
    from src import service_fit, service_index, cf_model
    movies = {0: 100, 1: 200, 2: 300, 3: 400}
    monkeypatch.setattr(service_index, "available", lambda: True)
    monkeypatch.setattr(service_index, "any_service_ids", lambda exclude_free=True: {100, 300, 400})
    monkeypatch.setattr(cf_model, "movie_at", lambda i: {"title": f"m{i}", "year": 2000, "tmdb_id": movies[i]})
    taste = types.SimpleNamespace(scores=np.array([0.9, 0.8, 0.1, 0.0]))
    picks = service_fit.full_catalog_picks(taste, n=10)
    assert [m["title"] for m, _ in picks] == ["m0", "m2"]           # m1 isn't on a service, m3 scores 0
    assert picks[0][1] < picks[1][1] <= 100.0                       # rank among the 3 movies on a service


def test_full_catalog_is_off_until_its_test_ships():
    from src import service_fit
    path = ROOT / "data" / "service_fit_full_confirm.json"
    if not path.exists():
        assert service_fit.full_catalog_passed() is False
    else:
        assert service_fit.full_catalog_passed() == bool(json.loads(path.read_text()).get("ships"))


def test_full_pool_maps_movielens_to_service_catalogs(tmp_path, monkeypatch):
    import full_pool
    pd.DataFrame({"movieId": [10, 11, 12], "imdbId": [1, 2, 3], "tmdbId": [100, 200, 300]}).to_csv(
        tmp_path / "links.csv", index=False)
    data = tmp_path / "data"; data.mkdir()
    (data / "service_index.json").write_text(json.dumps({"services": {"Netflix": [100], "Max": [300]}}))
    monkeypatch.setattr(full_pool, "ROOT", tmp_path)
    pos = pd.DataFrame({"item": [0, 1, 2], "movieId": [10, 11, 12]})
    in_pool, on = full_pool.full_catalog(tmp_path, pos, 3, ["Netflix", "Max"])
    assert in_pool.tolist() == [True, False, True]
    assert on["Netflix"].tolist() == [True, False, False] and on["Max"].tolist() == [False, False, True]


def test_recent_movies_come_from_wikidata_only():
    src = (ROOT / "training" / "fetch_wikidata.py").read_text()
    assert "wdt:P4947" in src and "service_index.json" in src
    assert "api.themoviedb.org" not in src and "tmdb_catalog" not in src


def test_css_pruner_keeps_fstring_keys_and_not_selectors():
    sys.path.insert(0, str(ROOT / "tools"))
    import prune_css
    dead = prune_css.make_is_dead('key=f"svc_tile_{x}" class="sf-name" key="mood_chip_1"', "stButton")
    assert not dead('[class*="st-key-svc_tile_on_"] button')
    assert not dead('[class*="st-key-mood_chip_"]:not(.st-key-mood_chip_row) button')
    assert not dead('div.stButton>button') and not dead('.sf-name')
    assert dead('.sf-plan-row') and dead('.st-key-sf_remind button')


def test_genre_words_use_real_genres_when_the_table_exists(monkeypatch):
    from src import mood
    monkeypatch.setattr(mood, "_genre_table", lambda: [{"Horror"}, {"Comedy", "Horror"}, set()])
    assert mood.genre_scores("Horror").tolist() == [1.0, 1.0, 0.0]
    assert mood.genre_scores("Comedy").tolist() == [0.0, 1.0, 0.0]


def test_mood_rows_never_fill_with_off_mood_movies():
    src = (ROOT / "app.py").read_text()
    assert "fallback=_mood_first(fallback)" in src           # thin rows stay shorter rather than off-mood
    assert 'both=[it for it in items if _n_genres(it)==len(_genre_sc)]' in src
    assert 'ordered=_genre_order(ordered)' in src            # Top Picks follow genre words too
    assert '_m["genre"] = _mood_genre' not in src           # no more stamping the searched genre on every movie


def test_catalog_builder_retries_a_timeout(monkeypatch):
    sys.path.insert(0, str(ROOT / "tools"))
    import build_service_index as b
    import requests
    calls = {"n": 0}

    class R:
        status_code = 200
        def raise_for_status(self): pass
        def json(self): return {"ok": True}

    def fake_get(*a, **k):
        calls["n"] += 1
        if calls["n"] < 3:
            raise requests.exceptions.ReadTimeout("slow")
        return R()
    monkeypatch.setattr(b.requests, "get", fake_get)
    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    assert b.get("/x", {}, {}) == {"ok": True} and calls["n"] == 3


def test_step2_lists_crime_and_length_chip_says_runtime():
    from src.recommender import GENRES
    assert "Crime" in GENRES and len(GENRES) == 14            # two full rows of seven in Step 2
    assert '("Under 2 hours long", "under 2 hours")' in (ROOT / "src" / "actions.py").read_text()


def test_length_search_looks_deeper_and_says_why_when_empty():
    src = (ROOT / "app.py").read_text()
    assert "for end in (cap, cap * 3, cap * 6):" in src           # under 90 minutes scans up to 480 candidates
    assert "Nothing in your matches is that short." in src and "Nothing in your matches is that long." in src
    assert "_asked = _asked_genre_scores()" in src                 # both-genre order survives slot replacements


def test_launch_d_showroom_and_profile_rules():
    src = (ROOT / "app.py").read_text()
    assert "MAX_SEARCH_PARTS = 3" in src and "Up to 3 at a time." in src           # mood bar: three parts at most
    assert 'unverified = {"violent": {"Action", "Thriller"}' in src               # no fan tags: don't vouch for it
    assert "500 if (_spec_t.get(\"max\") or _spec_t.get(\"min\")) else 150" in src  # time limits pull a deeper pool
    assert "sf_prices_wrap" not in src and "How Your Services Works" in src         # prices gone; explanation moved
    assert 'key="imp_row"' in src and 'key="privacy_cancel"' in src
    css = (ROOT / "src" / "ui" / "styles.css").read_text()
    assert "grid-template-columns:16px minmax(180px,280px) minmax(0,1fr)" in css   # How It Works: three columns
    assert '[class*="st-key-svc_tile_"] div.stButton > button{width:100% !important;height:100% !important;' in css


def test_no_bare_horizontal_containers():
    """Older Streamlit (1.48, allowed by requirements) has no horizontal=True; every use goes through a fallback."""
    import re
    src = (ROOT / "app.py").read_text()
    for m in re.finditer(r"st\.container\([^)]*horizontal=True", src):
        before = src[max(0, m.start() - 200):m.start()]
        assert "try:" in before, src[m.start() - 80:m.end()]


def test_launch_d3_rank_and_prompt_position():
    src = (ROOT / "app.py").read_text()
    assert 'f"#{k}") + \'</span></div>\'' in src                     # See All: rank, not identical percents
    card = src[src.index("def render_showroom_card_fragment"):src.index("def render_card_actions")]
    assert card.index('key=f"showroom_controls_') < card.index('key=f"card_rate_')   # "Liked it?" below the controls


def test_mission_and_reproducibility_are_consistent():
    readme = (ROOT / "README.md").read_text()
    assert "**Mission:**" in readme and "Always know what to watch next." in readme    # same promise as the app
    assert (ROOT / "training" / "benchmark_ml20m.ipynb").exists()                      # anyone can rerun the test
    assert not (ROOT / "LICENSE").exists() and "All rights reserved" in readme         # license opens after usage proof
