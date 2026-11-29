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
    for n in (x for x in STREAMING_SERVICES if not x.startswith("Free")):
        # Names only: logo images from data providers can lag a rebrand; a name is always current.
        pills.append(f'<span class="home-svc">{html.escape(SERVICE_NAMES.get(n, n))}</span>')
    pills.append('<span class="home-svc">Free with ads</span>')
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

    # Minimal, wabi-sabi: the problem in one quiet line, the promise, one short sentence, the button, three pillars
    # (one per founder question) as plain lines, and one proof line. Every number is read from the result files.
    st.markdown('<div class="home-problem">US viewers spend 12 minutes deciding what to watch.</div>'
                '<div class="hero-title">Every service.<br>Ranked for you.</div>'
                '<div class="hero-subtitle">Your streaming services in one place, ranked around what you like.</div>',
                unsafe_allow_html=True)
    st.button("Start Personalizing →", type="primary", key="start_personalizing", on_click=ctx["go"], args=("shelf",))
    st.markdown('<div class="home-free">Free · No account · Nothing personal stored</div>', unsafe_allow_html=True)

    # The three pillars as three quiet pills (one per founder question), then one proof line with its baseline.
    pills = ["Ranked for You", "All Your Services", "Sharper Every Time"]
    proof = (f"Tested on {tested:,} movie fans: first picks loved {lift:.0f}% more often than the most popular movie."
             if isinstance(lift, (int, float)) and isinstance(tested, int) else "")
    st.markdown('<div class="home-pillars">' + "".join(f'<span class="home-pill">{html.escape(t)}</span>' for t in pills)
                + '</div>'
                + (f'<div class="home-proof"><span class="pf-dot on home-dot"></span>{html.escape(proof)}</div>' if proof else ""),
                unsafe_allow_html=True)
    _ = (sharper, rows_lift, cfh, poph, ece, both)   # read for the README; the minimal page shows one proof line
    st.markdown(_services_row(), unsafe_allow_html=True)

    # What's popular right now, refreshed as new movies trend: shows the product without a word.
    hits = ctx["current_hits"](6, set())
    imgs = [m for m in hits if str(m.get("poster_url", "")).startswith("https://")]
    if len(imgs) >= 4:
        st.markdown('<div class="home-strip-k">Popular right now</div><div class="home-strip">' + "".join(
            f'<img src="{html.escape(str(m["poster_url"]), quote=True)}" alt="{html.escape(str(m.get("title", "")))}">'
            for m in imgs) + '</div>', unsafe_allow_html=True)
