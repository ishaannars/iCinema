"""Home: the promise, the button, one tested number, the models behind it, then the art and the services.

Every number is read from the results files, so it always matches the README. The page leads with the
one result an everyday visitor cares about (first picks loved more often); the rest of the testing sits
in the README and the Profile tab for anyone who wants it.
"""
import html
import json
from pathlib import Path

import streamlit as st

from src.model_names import MODELS_TOTAL
from src.tested_settings import load_offline_results

ROOT = Path(__file__).resolve().parents[2]


def _ece():
    try:
        lv = json.loads((ROOT / "data" / "love_chance.json").read_text())
        return float(lv["test_ece"]) if lv.get("ships") else None
    except Exception:
        return None


# Current names (2026): Max went back to HBO Max in July 2025, and Apple TV+ became Apple TV in October 2025.
SERVICE_NAMES = {"Max": "HBO Max", "Apple TV+": "Apple TV"}


def _services_row():
    """“Works with” and each service as one pill: its own logo and its current name."""
    from src.ui.watch import STREAMING_SERVICES
    try:
        from src.watch_providers import service_logos
        logos = service_logos() or {}
    except Exception:
        logos = {}
    pills = []
    for n in STREAMING_SERVICES:
        # The service's current logo from TMDB's live provider list (JustWatch data), then its current name.
        url = next((u for u in (logos.get(n) or []) if str(u).startswith("https://")), None)
        img = f'<img class="home-svc-logo" src="{html.escape(url, quote=True)}" alt="">' if url else ""
        label = "Free with Ads" if n.startswith("Free") else SERVICE_NAMES.get(n, n)
        pills.append(f'<span class="home-svc">{img}{html.escape(label)}</span>')
    return f'<div class="home-svcs"><span class="home-svcs-k">Works with</span>{"".join(pills)}</div>'


def _learning_curve_passed():
    """True only if training/confirm_learning_curve.py found picks improve with more choices (CI above zero)."""
    try:
        return bool(json.loads((ROOT / "data" / "learning_curve_confirm.json").read_text()).get("claim_allowed"))
    except Exception:
        return False


def render_home(ctx):
    """One screen, read top to bottom by someone who has never heard of iCinema:
    what it does for you, how (three steps), the button, why to believe it, then the services it covers."""
    ctx["logo"]()
    off = load_offline_results() or {}
    lifts = off.get("lifts_three_likes_vs_popularity") or {}
    lift, rows_lift = lifts.get("hit@1"), lifts.get("recall@10")
    tested = off.get("held_out_users")
    cfh = ((off.get("three_likes") or {}).get("cf") or {}).get("hit@1")
    poph = ((off.get("full") or {}).get("popularity") or {}).get("hit@1")
    ece = _ece()
    both = isinstance(cfh, (int, float)) and isinstance(poph, (int, float))
    sharper = _learning_curve_passed()

    # Minimal, wabi-sabi: the problem in one quiet line, the promise, one sentence, the button, one proof line.
    # Every number is read from the result files.
    # Headline = the promise (always, the next one). Subtitle = the problem, then how, in two short sentences
    # (US viewers spend about 12 minutes choosing; Gracenote, 2026).
    st.markdown('<div class="hero-title">Always know<br>what to watch next.</div>'
                '<div class="hero-subtitle">Skip the 12-minute scroll. iCinema learns what you love and finds your '
                'best match across every streaming service you have.</div>',
                unsafe_allow_html=True)
    _sp = st.session_state.get("shared_pick")
    if _sp:
        # Someone sent this movie: the visitor sees it, then gets their own picks after two quick steps.
        _yr = f' ({_sp["year"]})' if _sp.get("year") else ""
        st.markdown(f'<div class="home-shared"><span class="home-shared-k">Shared with you</span>'
                    f'<span class="home-shared-t">{html.escape(_sp["title"])}{_yr}</span>'
                    f'<span class="home-shared-n">A friend thinks you’ll like this. Two quick steps, and iCinema picks yours too.</span></div>',
                    unsafe_allow_html=True)
    st.button("Start Personalizing →", type="primary", key="start_personalizing", on_click=ctx["go"], args=("shelf",))
    st.markdown('<div class="home-free">' + "".join(f'<span class="home-free-pill">{t}</span>'
                for t in ("Free", "No account", "Nothing personal stored")) + '</div>', unsafe_allow_html=True)

    # One proof line with its baseline (the headline and subtitle carry the promise; no pillar pills).
    who = f"{int(tested):,} movie fans" if isinstance(tested, (int, float)) else "movie fans the models never saw"
    if not isinstance(lift, (int, float)) and both and poph:
        lift = (cfh / poph - 1) * 100          # same numbers as Profile's "8.0% vs 5.4%"
    proof = (f"Tested on {who}: first picks loved {lift:.0f}% more often than the most popular movie."
             if isinstance(lift, (int, float)) else "")
    if proof:
        st.markdown(f'<div class="home-proof"><span class="pf-dot on home-dot"></span>{html.escape(proof)}</div>',
                    unsafe_allow_html=True)
    _ = (sharper, rows_lift, cfh, poph, ece, both)   # read for the README; the minimal page shows one proof line
    # What's popular right now, refreshed as new movies trend: shows the product without a word.
    hits = ctx["current_hits"](6, set())
    imgs = [m for m in hits if str(m.get("poster_url", "")).startswith("https://")]
    if len(imgs) >= 4:
        st.markdown('<div class="home-strip-k">Popular right now</div><div class="home-strip">' + "".join(
            f'<img src="{html.escape(str(m["poster_url"]), quote=True)}" alt="{html.escape(str(m.get("title", "")))}">'
            for m in imgs) + '</div>', unsafe_allow_html=True)
    st.markdown(_services_row(), unsafe_allow_html=True)
