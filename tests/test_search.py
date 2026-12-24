"""The search is one system: what's typed adds to what's on, and the parts read back the same way."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ui.mood_time import merge, parse  # noqa: E402


def test_typing_adds_to_the_search():
    assert parse(merge("funny", "under 2 hours")) == parse("funny, under 2 hours")
    assert parse(merge("dark, not violent", "slow-burn"))["avoid"] == ["violent"]
    assert parse(merge("dark", "slow-burn"))["mood"] == "dark slow-burn"


def test_a_new_length_or_movie_replaces_the_old_one():
    assert parse(merge("funny, under 90 min", "under 2 hours"))["max"] == 120
    assert parse(merge("funny, like Inception", "like Heat"))["like"] == "Heat"


def test_a_searched_movie_plus_a_mood_becomes_like_the_movie():
    p = parse(merge("inception", "funny", current_title="Inception"))
    assert p["like"] == "Inception" and p["mood"] == "funny"
    p = parse(merge("mind-bending", "Inception", typed_title="Inception"))
    assert p["like"] == "Inception" and p["mood"] == "mind-bending"


def test_a_movie_typed_alone_keeps_the_filters():
    p = parse(merge("under 90 min, not violent", "Inception", typed_title="Inception"))
    assert p["mood"] == "inception" and p["max"] == 90 and p["avoid"] == ["violent"] and p["like"] is None


def test_every_part_of_the_search_has_one_rule():
    """The written rule in app.py names every part for every state, so nothing is decided ad hoc."""
    src = _app_src()
    for part in ("tokens", "tonight", "top_result", "top_picks", "shows", "explore"):
        assert f'"{part}"' in src
    for state in ("none", "mood", "movie", "like"):
        assert f'"{state}"' in src


def test_undo_is_not_in_the_pill_row():
    src = _app_src()
    assert "st.columns([2.75,0.62,0.90]" not in src      # the old three-column pill row with Undo inside it
    assert "undo_back_" in src


def test_a_movie_typed_with_a_length_keeps_both():
    p = parse(merge("funny", "Inception under 2 hours", typed_title="Inception"))
    assert p["like"] == "Inception" and p["mood"] == "funny" and p["max"] == 120


def test_love_chance_reads_the_rank_it_was_tested_on():
    """The calibration table was fit on rank among the 600 most-loved unseen movies, so the pill reads that rank."""
    from src.ui.cards import fit_head
    assert fit_head({"love_top_pct": 2, "fit_top_pct": 40}, 0) == fit_head({"fit_top_pct": 2}, 0)
    assert fit_head({"fit_top_pct": 40}, 0) == fit_head({"love_top_pct": 40}, 0)


def test_home_shows_the_baseline_next_to_the_lift():
    src = (ROOT / "src" / "screens" / "home.py").read_text()
    assert "than the most popular movie" in src and "current_hits" in src   # the baseline sits next to the lift


def test_ready_page_lists_only_running_models_with_five_word_jobs():
    import ast
    src = (ROOT / "src" / "screens" / "ready.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_ready_models")
    jobs = [c.elts[2].value for c in ast.walk(fn) if isinstance(c, ast.Tuple) and len(c.elts) == 3
            and isinstance(c.elts[2], ast.Constant) and isinstance(c.elts[2].value, str)]
    assert jobs and all(len(j.replace(",", "").split()) == 5 for j in jobs), jobs


def test_screens_live_in_their_own_files():
    """app.py routes; Home and the ready page are their own modules, importable on their own."""
    import importlib
    for name in ("src.screens.home", "src.screens.ready"):
        assert (ROOT / (name.replace(".", "/") + ".py")).exists()
    src = _app_src()
    assert "from src.screens.home import render_home" in src and "from src.screens.ready import render_ready_summary" in src


def test_stylesheet_ships_in_whole_rules_under_the_size_limit():
    """One ~200k-character <style> block was cut off in the browser; it now ships in balanced pieces."""
    from src.ui import app_css, css_chunks
    css = app_css()
    parts = css_chunks(css)
    assert "".join(parts) == css and all(len(p) <= 60000 for p in parts)
    assert all(p.count("{") == p.count("}") for p in parts)


def test_a_movie_search_is_one_focused_answer():
    src = _app_src()
    assert '"movie": {"tokens": "X, editable", "tonight": None' in src
    assert "like Inception”\"" not in src


def test_only_new_releases_are_credited_to_the_new_release_model():
    """The order-model blend used to label every blended movie "new", so a 2014 film said "New, from filmmakers…"."""
    src = _app_src()
    i = src.index("cf=_nr_affinity(movie,nr_view)")
    block = src[i:i + 300]
    assert 'cf_source_by_title[movie["title"]]="new"' in block.split("if cf is not None and _seq_vec")[0]


def test_new_styles_only_touch_what_they_name():
    """Every rule from Batch 60 on is scoped to a keyed box or one of iCinema's own classes, so a fix on
    one screen can't reach into another. (A broad rule in Batch 62 stacked the whole Step 1 shelf.)"""
    import re
    css = (ROOT / "src" / "ui" / "styles.css").read_text()
    block = re.sub(r"/\*.*?\*/", "", css[css.index("/* ==== Batch 60"):], flags=re.S)
    own = (r'\.st-key-|\[class\*="st-key-|\.(q-|step2|ready|search-|selection|sel-|pcard|genre|hero|home|live-hit|'
           r'why-|mix-|svc-|services-|data-|poster|watch-|ratings|profile-|shero-|pc-|plike-|showroom-|hit-|pf-|imp-|rs-|sf-)')
    allowed = {"body:has(.q-block) .block-container"}
    for group in re.findall(r"([^{}]+)\{", block):
        for sel in (x.strip() for x in group.split(",")):
            if sel and not sel.startswith("@") and sel not in allowed:
                assert re.search(own, sel), f"unscoped CSS selector: {sel}"


def test_title_search_puts_the_known_movie_first():
    from src.tmdb_catalog import rank_search_results
    items = [{"title": "Bikini Inception", "vote_count": 12}, {"title": "Inception: The Cobol Job", "vote_count": 140},
             {"title": "Inception", "vote_count": 38000}, {"title": "The Crack: Inception", "vote_count": 300},
             {"title": "Inception of Seeing", "vote_count": 150}]
    out = [i["title"] for i in rank_search_results(items, "inception")]
    assert out[0] == "Inception" and "Bikini Inception" not in out
    assert out[1] == "The Crack: Inception"


def test_a_reload_opens_the_normal_showroom():
    """A search is for this visit only: it isn't saved, and a restored profile starts with no search."""
    app = _app_src()
    snap = app[app.index("def profile_snapshot"):app.index("def _snapshot_signature")]
    assert "mood_active" not in snap
    assert 'st.session_state.mood_active = ""' in (ROOT / "src" / "app_state.py").read_text()


def test_one_why_popup_for_cards_and_tonight():
    src = _app_src()
    assert src.count("why_popup_html(") >= 3          # the definition, every card, and Tonight's Show
    assert "What decided this pick" in src


def test_movie_search_asks_the_one_question_that_tells_two_people_apart():
    src = _app_src()
    assert "Save to Watch" in src and "I’ve Seen It" in src and "How was it?" in src
    assert "def _fork_answer(title, movie, value):" in src


def test_like_blend_test_orders_by_both_ranks():
    """The blend in training/confirm_like_blend.py: w=0 keeps closest first, w=1 is pure fit."""
    import ast
    import numpy as np
    src = (ROOT / "training" / "confirm_like_blend.py").read_text()
    ns = {"np": np}
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in ("ranks01", "blend_order"):
            exec(compile(ast.Module([node], []), "blend", "exec"), ns)
    near = np.array([10, 11, 12])
    close, fit = np.array([0.9, 0.5, 0.1]), np.array([0.1, 0.2, 0.9])
    assert list(ns["blend_order"](near, close, fit, 0.0)) == [10, 11, 12]
    assert list(ns["blend_order"](near, close, fit, 1.0)) == [12, 11, 10]
    src_app = _app_src()
    assert "_like_blend_weight()" in src_app and "like_blend_confirm.json" in src_app


def test_seen_thumbs_train_the_personal_model_only_after_their_test():
    import json
    import src.ml_engine as ml
    path = ROOT / "data" / "seen_thumbs_confirm.json"
    existed = path.exists()
    old = path.read_text() if existed else None
    try:
        if existed:
            path.unlink()
        assert ml.seen_thumbs_ship() is False                       # no result yet: thumbs don't train it
        path.write_text(json.dumps({"ship": True, "auc": {"saves_and_skips": 0.49}}))
        assert ml.seen_thumbs_ship() is False                       # a chance-level baseline can't count
        path.write_text(json.dumps({"ship": True, "auc": {"saves_and_skips": 0.68}}))
        assert ml.seen_thumbs_ship() is True
    finally:
        if existed:
            path.write_text(old)
        elif path.exists():
            path.unlink()


def test_movie_plus_mood_stays_inside_the_movie_matches():
    """'Inception' + 'Funny' must order Inception's closest matches by mood, never pull in unrelated funny films."""
    src = _app_src()
    assert "if _mood is not None and top_all and not _like_source():" in src
    assert "Movie + mood (\"Inception\" + \"Funny\")" in src
    assert '"like":  {"tokens": "X + mood, editable", "tonight": None, "top_result": True' in src


def test_meaning_search_only_runs_after_its_test():
    import src.mood as mood
    mood._embed.cache_clear()
    if not (ROOT / "data" / "mood_embed_confirm.json").exists():
        assert mood._embed() is None
    assert "def _meaning(query):" in (ROOT / "src" / "mood.py").read_text()


APP_FILES = ("app.py", "src/actions.py", "src/ui/parts.py")   # app.py, split into modules (restructure)


def _app_src():
    return "\n".join((ROOT / f).read_text() for f in APP_FILES)


def _fn_src(path, name):
    import ast
    for f in (APP_FILES if path == "app.py" else (path,)):
        src = (ROOT / f).read_text()
        node = next((n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == name), None)
        if node is not None:
            return ast.get_source_segment(src, node)
    raise AssertionError(f"{name} not found")


def test_search_tiles_tap_across_the_whole_tile():
    """A tooltip (help=) wraps a button in a box sized to its hidden label, which shrank the tap area to a
    thin strip. Tile buttons stretch instead, and the stylesheet stretches every box around them."""
    body = _fn_src("app.py", "_render_search_tiles")
    assert "help=" not in body and "use_container_width=True" in body
    grid = _fn_src("app.py", "_render_services_grid")
    assert "help=" not in grid
    css = (ROOT / "src" / "ui" / "styles.css").read_text()
    assert '[class*="st-key-hit_tile_"] [class*="st-key-search_result_"] div' in css


def test_step1_is_one_tap_to_like():
    """Step 1 has one action, Like: no Favorite button, and tapping a search poster likes it."""
    shelf = _fn_src("app.py", "render_shelf_fragment")
    assert '"Favorite"' not in shelf and "Add as Favorite" not in shelf
    assert "like_search_result" in shelf


def test_every_page_counts_the_same_models():
    from src.model_names import MODELS_TOTAL, PICKING
    assert MODELS_TOTAL == 12 and len(PICKING) == 10
    for path in ("app.py", "src/screens/home.py", "src/screens/ready.py"):
        src = (ROOT / path).read_text()
        assert "10 + 1" not in src and "models picking" not in src
        assert " of 11 models" not in src.replace("MODELS_TOTAL", "")


def test_title_search_drops_near_unknown_matches():
    from src.tmdb_catalog import rank_search_results
    items = [{"title": "Oldboy", "vote_count": 9000}, {"title": "Oldboy", "vote_count": 3000},
             {"title": "Super Oldboy", "vote_count": 6}, {"title": "Oldboys", "vote_count": 40}]
    out = [(i["title"], i["vote_count"]) for i in rank_search_results(items, "oldboy")]
    assert out == [("Oldboy", 9000), ("Oldboy", 3000)]


def test_show_cards_print_a_percent_only_when_calibrated():
    """Show odds must pass training/confirm_tv_calibration.py; until then a card shows its rank."""
    src = (ROOT / "src" / "ui" / "shows.py").read_text()
    assert "tv.love_chance(rank, total)" in src and 'for you"' in src
    assert '% match"' not in src


def test_profile_shows_one_section_at_a_time():
    src = _app_src()
    assert '["Your Likes", "Your Services", "How It Works", "Privacy"]' in src and "Clear your likes, saves, Seen, and answers" in src
    assert '"Edit My Likes"' not in src


def test_one_skip_then_never_show():
    """Unwatched cards have one negative action, Skip. "Never Show" appears only after a Skip and replaces
    the skip with Not for Me. Thumbs are kept for movies you've seen (the "Liked it?" prompt and Seen tab)."""
    src = _app_src()
    assert 'key=f"dislike_{row_name}' not in src and 'key=f"tonight_dislike_' not in src
    assert "card_never_" in src and "tonight_never_" in src
    body = _fn_src("app.py", "never_show_skipped")
    assert '_drop_last_event(title, "skip")' in body and "dislike_movie(" in body


def test_search_art_is_keyed_by_year_so_remakes_differ():
    src = (ROOT / "src" / "tmdb_catalog.py").read_text()
    assert 'result[f"{title} ({year})"] = url' in src and 'result[f"tmdb:{tmdb_id}"] = url' in src
    assert 'art.get(f"tmdb:' in _fn_src("app.py", "_render_search_tiles")


def test_avoiding_violence_is_never_quietly_undone():
    body = _fn_src("app.py", "_avoid_filter")
    assert "kept if len(kept) >= 4 else items" not in body
    assert '"Crime"' in body and "quantile(sc[sc > 0], 0.25)" in body


def test_home_says_what_it_does_first():
    src = (ROOT / "src" / "screens" / "home.py").read_text()
    assert "Your next favorite movie" in src and "home-free-pill" in src and '"No account"' in src
    assert "ranks movies across every streaming app" in src          # the promise in one sentence (no pillar pills)
    assert "taste" not in src.lower().replace("taste_", "")          # the word stays out of iCinema copy
    assert '"Max": "HBO Max"' in src and '"Apple TV+": "Apple TV"' in src


def test_a_replacement_after_skip_respects_what_you_avoid():
    """Goodfellas slid in after a Skip under "Nothing too violent": replacements now pass the same filter,
    and TMDB's own genre ids (80 Crime, 10752 War, 27 Horror) count as genres."""
    assert "_avoid_ok(" in _fn_src("app.py", "_advance_showroom_slot")
    assert "genre_ids" in _fn_src("app.py", "_avoid_filter")
    assert '"genre_ids"' in (ROOT / "src" / "tmdb_catalog.py").read_text()


def test_search_tiles_use_each_results_own_backdrop():
    assert 'm.get("backdrop_url")' in _fn_src("app.py", "_render_search_tiles")
    assert '"backdrop_url"' in (ROOT / "src" / "tmdb_catalog.py").read_text()


def test_a_looked_up_movie_keeps_its_own_picture_everywhere():
    src = _app_src()
    assert src.count("_art_for(m, ") >= 2                      # Saved and Seen
    assert 'poster = str(src.get("poster_url") or ident.get("poster_url")' in src   # the search's large card
    assert '_art_for' in _fn_src("app.py", "_art_for") and "tmdb:" in _fn_src("app.py", "_art_for")


def test_front_page_service_pills_show_current_logos():
    """Each service pill shows its logo from TMDB's live provider list (so a rebrand updates by itself) and its name."""
    body = _fn_src("src/screens/home.py", "_services_row")
    assert "service_logos()" in body and "home-svc-logo" in body and 'startswith("https://")' in body


def test_front_page_model_claim_is_counted_from_result_files():
    """FTC-style substantiation: the "each passed a test" line is only shown if every model's file says PASS."""
    from src.claims import EVIDENCE, audit
    from src.model_names import MODELS_TOTAL
    assert len(EVIDENCE) == MODELS_TOTAL and len(audit()) == MODELS_TOTAL
    body = _fn_src("src/screens/home.py", "render_home")
    assert ("Each passed a test" not in body) or ("models_passed()" in body)   # never claimed without the count


def test_horror_and_war_always_leave_under_nothing_too_violent():
    """Caught by the smoke test: Train to Busan and The Wailing showed under "Nothing too violent" because fans
    never tagged them "violence". Horror and War now leave on genre alone."""
    body = _fn_src("app.py", "_avoid_filter")
    assert "always_out" in body and '"violent": {"Horror", "War", "Crime"}' in body and "_genres(m) & out_genres" in body


def test_value_proposition_is_on_every_surface():
    """Every service. Ranked for you.: front page pillars, README opening and founder table, and the Showroom
    showing it learns (one line per founder question: painful, shared, recurring)."""
    home = (ROOT / "src" / "screens" / "home.py").read_text()
    assert "Your next favorite movie" in home and "on any service" in home
    readme = (ROOT / "README.md").read_text()
    assert "**Your next favorite movie, on any service.**" in readme and "**Recurring?**" in readme
    assert "pf-readout" in _app_src()      # what it has learned from you: "Based on …" in Your Likes


def test_only_my_services_filters_every_row():
    """All your services, fully: with the switch on, rows fill only from movies streaming on your apps."""
    src = _app_src()
    assert 'st.toggle("Only show movies on my services", key="only_mine")' in src
    assert 'ordered=[it for it in ordered if it[1]["title"] in _mine_ok]' in src
    assert '(not _only or item[1]["title"] in _mine_ok)' in src


def test_only_my_services_switch_rebuilds_the_showroom():
    """Caught by the smoke test: the switch was missing from the build key, so rows were reused unchanged."""
    assert 'bool(ss.get("only_mine"))' in _fn_src("app.py", "_build_key")


def test_quick_reuse_never_keeps_off_service_rows():
    """Caught by the smoke test: a Save marks the next run as a quick reuse, which kept the old rows even after
    "Only show movies on my services" was turned on. Reuse now requires the same services, switch, and search."""
    src = _app_src()
    assert 'st.session_state.get("_slots_hard_key") == _hard' in src and '"_slots_hard_key": _hard' in src


def test_batch96_screens_follow_the_feedback():
    """Profile has three sections (no Activity); How It Works opens on the active models; the popup hint is
    "Tap a bar for its method"; the learning line is gone; the "+ Add" tile is gone; the edit button covers likes."""
    src = _app_src()
    assert '["Your Likes", "Your Services", "How It Works", "Privacy"]' in src and "Tap a bar for its method" in src
    assert "Learning from" not in src and "add_like_tile" not in src and "Edit Your Answers & Likes" in src
    assert '"models": models_html + methodology_html' in src


def test_batch97_feedback():
    """A mood narrows rows (no comedy under "dark and tense"); Undo lives in the card's action row; the Profile
    tab is its own fragment, so switching sections doesn't rebuild the Showroom; key answers are pills."""
    mood = _fn_src("app.py", "_render_showroom")
    assert "_clash_words" in mood and "out=hit+near" in mood
    src = _app_src()
    assert "undo_pop_" in src and "def render_profile_tab():" in src and "render_profile_tab()" in src
    assert "ready-pill" in (ROOT / "src" / "screens" / "ready.py").read_text()
    assert "home-pill" not in (ROOT / "src" / "screens" / "home.py").read_text()   # pillar pills removed (Batch 98)


def test_seen_and_saved_keep_the_showroom_title_art():
    """Seen showed plain backdrops with typed titles instead of the movie's own title art from the Showroom."""
    body = _fn_src("app.py", "_art_for")
    assert body.index('art.get(f"tmdb:') < body.index('m.get("backdrop_url")')
    tiles = _fn_src("app.py", "_render_search_tiles")
    assert tiles.index('art.get(f"tmdb:') < tiles.index('m.get("backdrop_url")')   # search tiles match too


def test_service_fit_shows_numbers_only_when_tested():
    """Your Services: expected loves per service appear only if the service-fit model passed its test;
    otherwise plain pick counts. It is worded as loving, never watching."""
    src = _fn_src("app.py", "_render_service_fit")
    assert "Also Has Your Top Picks" in src and "Clear choice" in src and "Close call" in src
    from src.service_fit import fit
    rows = fit([("A", .6), ("B", .5)], {"A": {"p": ["n"]}, "B": {"p": ["n", "h"]}}, ["n", "h"],
               lambda a, name: name in ((a or {}).get("p") or []))
    assert rows[0] == ("n", 1.1, 2) and rows[1] == ("h", 0.5, 1)


def test_popup_bars_add_up_and_services_ignore_searches():
    """Each bar names how many models it holds (the fan bar holds 4 with the ranker), so the bars add up to
    "N of 12 models"; Your Services scores your usual picks, never a search or mood."""
    src = _app_src()
    assert "why-model-count" in src and "for n, t, sh in mix[:5]" in src
    assert "st.session_state.sf_base=dict(payloads)" in src and 'st.session_state.get("sf_base")' in src
    assert "movies only, in the US" in src      # the footnote, in a plain sentence


def test_search_actions_and_short_rows():
    """The button says "Movies Like X" when a title matches; a poster opens that movie; "Search X" opens no
    card; rows with fewer than 4 cards start at the left; Tonight's Show never says "best overall" over nothing."""
    src = _app_src()
    assert "Adjust My Showroom" in src and "_pick_search_movie" in src and "Save to Watch" in src
    assert 'st.session_state.get("search_origin") == "search"' in src and "shero_done_row" not in src
    assert "no empty gaps at the left" in src and "_row_dupes" in src


def test_moods_use_the_words_fans_use():
    from src.mood import expand
    q = expand("legal")
    assert "courtroom" in q and "lawyer" in q and q.startswith("legal")


def test_genre_lift_reads_its_result_file():
    """Option D2 shipped by its pre-written rule; the app applies it only when the result file says ships."""
    src = _app_src()
    assert "genre_rerank_v2_confirm.json" in src and '_d2.get("ships")' in src and "objective+=_genre_lift" in src


def test_final5_honesty_and_consistency():
    """Fan models show as running only when a like has fan data; ratings never say "TMDB"; shows and movies use the
    same pill row; a Seen "Loved it" becomes a like; Your Money compares value only across priced services."""
    src = _app_src()
    assert "_fu = _fans_usable()" in src and "Like one older favorite" in src
    assert "price_line(cand)" in src and "len(adds[n]) >= 5" in src
    cards = (ROOT / "src" / "ui" / "cards.py").read_text()
    assert '"TMDB {' not in cards and "Viewers {" in cards
    assert "[3.35, 0.90]" in (ROOT / "src" / "ui" / "shows.py").read_text()
    assert "liked_from_seen" in (ROOT / "src" / "actions.py").read_text()


def test_new_release_bridge_and_matching_popups():
    """A liked new release gets two fan-rated stand-ins from the new-release model so the fan models can use it;
    the show popup uses the same structure as the movie popup."""
    acts = (ROOT / "src" / "actions.py").read_text()
    assert "_nr.nearest(m, 2)" in acts and '"_cf_index"' in acts
    assert 'movie.get("_cf_index") is not None' in (ROOT / "src" / "cf_model.py").read_text()
    shows = (ROOT / "src" / "ui" / "shows.py").read_text()
    assert "why-models-label" in shows and "why-hint" in shows and "why-model-count" in shows
    from src.service_prices import from_price
    assert from_price("Netflix") == 8.99 and from_price("Free with Ads") is None


def test_one_wabi_sabi_palette():
    """Every color in the stylesheet comes from the palette: sumi, warm raised sumi, warm nezumi greys, kinari,
    koke moss, muted beni, black shadows. A blue, navy or cool grey anywhere fails the build."""
    import re
    css = (ROOT / "src" / "ui" / "styles.css").read_text()
    body = re.sub(r":root\s*\{[^}]*\}", "", css)
    ok_hex = {"#1c1c1c", "#242322", "#3a3734", "#f3f0ea", "#dcd8d0", "#ada9a2", "#8c8882", "#838a2d", "#b5443b",
              "#cbc7c0", "#4e4a45"}
    bad_hex = sorted({h.lower() for h in re.findall(r"#[0-9a-fA-F]{6}\b", body)} - ok_hex)
    ok_rgb = {(243, 240, 234), (173, 169, 162), (131, 138, 45), (28, 28, 28), (36, 35, 34), (0, 0, 0), (181, 68, 59)}
    found = {tuple(int(x) for x in m) for m in re.findall(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", body)}
    assert not bad_hex, bad_hex
    assert not (found - ok_rgb), sorted(found - ok_rgb)
    cfg = (ROOT / ".streamlit" / "config.toml").read_text()
    assert 'backgroundColor = "#1C1C1C"' in cfg and 'secondaryBackgroundColor = "#242322"' in cfg


def test_your_services_combined_page():
    """Facts first (posters + plain phrases, no counts), one service you don't have with a Why, recent releases,
    a picker when no services are chosen, and no switching or savings advice; one heading style across Profile."""
    src = _app_src()
    for s in ("On Your Services", "Also Has Your Top Picks", "New For You", "How This Works",
              "Most of your top picks", "Plenty of your top picks", "Where Your Top Picks Stream",
              "ranked by your taste, never by who pays"):
        assert s in src, s
    for gone in ("Your Plan", "Remind Me When to Switch", "a year less", "pause "):
        assert gone not in src, gone
    parts = (ROOT / "src" / "ui" / "parts.py").read_text()
    assert 'class="pf-title profile-likes-title">Your Likes' in parts
