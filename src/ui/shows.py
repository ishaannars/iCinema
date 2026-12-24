"""The "Shows for You" row: same card, popup, and buttons as movies, for TV shows.

Shown only when data/tv_knn.npz exists, i.e. the TV model beat "most popular shows" on held-out
people (training/confirm_tv_blend.py). The app passes in its shared helpers (ctx), so this file holds
only the show-specific parts.
"""
import html

import streamlit as st

from src import tv
from src.ui.cards import meta_html


def _act(ctx, kind, title, show):
    ss = st.session_state
    ss.external_movies[title] = dict(show)
    if kind == "save":
        ss.saved.add(title)
    elif kind == "seen":
        ss.seen.add(title)
        ss.saved.discard(title)
    else:
        ss.dismissed.add(title)
    ctx["record_event"](ss, kind, title, {"row": "Shows for You", "media": "tv"})
    ctx["queue_profile_save"]()


def _card(ctx, slot, entry):
    name, score, rank, total, anchor = entry[:5]
    fan_part, pop_part = (entry[5], entry[6]) if len(entry) >= 7 else (None, None)
    show = tv.details(name)
    if not show:
        return False
    title = show["title"]
    top = max(1, -(-100 * rank // max(total, 1)))
    # A percent only if the show odds passed their test; otherwise the honest number is the rank.
    chance = tv.love_chance(rank, total)
    pill_label = f"{chance}% chance" if chance is not None else f"#{int(slot) + 1} for you"
    # Real IMDb and RT scores (OMDb, via the show's IMDb id); TMDB's score only if IMDb has none.
    from src.live_ratings import get_live_ratings_batch
    from src.ui.cards import card_ratings, ratings_text
    from src.ui.mood_time import fmt
    live = (get_live_ratings_batch(((title, int(show.get("year") or 0), show.get("imdb_id") or ""),)) or {}).get(title) or {}
    parts = ratings_text(card_ratings(dict(show, tmdb_vote=show.get("tmdb_vote")), live))
    ratings = " · ".join(parts) or "Ratings unavailable"
    with st.container(key=f"showroom_controls_tv_{slot}"):
        pill, skip = st.columns([3.35, 0.90], gap="small")   # same proportions as the movie cards
        with pill:
            with st.popover(pill_label, use_container_width=True):
                # Same layout as the movie popup: each model's share of THIS show's score, then what it saw.
                mix = []
                if isinstance(fan_part, float) and isinstance(pop_part, float) and fan_part + pop_part > 0:
                    tot = fan_part + pop_part
                    fans_line = (f"People who loved {anchor} loved this show" if anchor
                                 else "Loved by fans of the movies you love")
                    mix = [("Fans like you", "item-kNN", fan_part / tot, fans_line),
                           ("Popular right now", "popularity", pop_part / tot, "How widely watched it is, which kept the row reliable in testing")]
                # Same structure and classes as the movie popup: kicker, headline pill, one reason, the bars that
                # decided it (each saying how many models it holds), the footer line, and the same hint.
                bars = "".join(
                    f'<details class="why-model"><summary><div class="why-model-top"><span class="why-model-name">{html.escape(n)}'
                    f'<span class="why-model-count">1 model</span></span><span class="why-model-pct">{round(sh * 100)}%</span></div>'
                    f'<div class="why-model-bar"><span style="width:{max(4, round(sh * 100))}%"></span></div></summary>'
                    f'<div class="why-model-method">{html.escape(t)} · {html.escape(d)}</div></details>' for n, t, sh, d in mix)
                head = f"About {chance}% chance you’ll love it" if chance is not None else f"#{rank:,} of {total:,} shows for you"
                lead = (mix[0][3] if mix else "Loved by fans of the movies you love")
                foot = (f"{len(mix)} models picked it" + (" · 1 set your odds" if chance is not None else "")
                        + f" · #{rank:,} of {total:,} shows")
                st.markdown(
                    '<div class="why-pop-kicker">Why it’s here · Show</div>'
                    f'<div class="why-pop-head">{html.escape(head)}</div>'
                    f'<div class="why-lead">{html.escape(lead)}</div>'
                    + (f'<div class="why-models-label">What decided this pick</div><div class="why-models">{bars}</div>' if bars else "")
                    + f'<details class="why-more-d"><summary>{html.escape(foot)} ›</summary>'
                    + '<div class="why-out-head">Shows get a rank, not a percent: a show percent was tested and failed '
                      '(reviewers loved 90% of the shows they rated, so it couldn’t tell loves apart). The rank beat '
                      '“most popular shows” on viewers it never saw.</div></details>'
                    + '<div class="why-hint">Tap a bar for its method</div>',
                    unsafe_allow_html=True)
        with skip:
            st.button("Skip", key=f"skip_tv_{slot}_{title}", use_container_width=True,
                      on_click=_act, args=(ctx, "skip", title, show))
    art = ctx["movie_thumb"](dict(show, year=""), show.get("backdrop_url") or show.get("poster_url"),
                             landscape=True, return_html=True)
    meta = [str(x) for x in (show.get("year") or "", ", ".join(show.get("tags", [])[:1])) if x]
    if show.get("episode_runtime"):
        meta.append(f"{fmt(show['episode_runtime'])} episodes")
    watch = tv.show_watch(show["tmdb_id"])
    st.markdown(ctx["card_html"](f"tv-premise-{slot}", art, title, show, {},
                                 f'<div class="poster-caption-year card-year">{meta_html(meta)}</div>'
                                 f'<div class="ratings">{ratings}</div>'
                                 f'<div class="watch-availability">{ctx["watch_line_html"](watch, title, st.session_state.get("streaming_services"))}</div>'),
                unsafe_allow_html=True)
    a, b = st.columns(2, gap="small")
    with a:
        st.button("Save", key=f"save_tv_{slot}_{title}", use_container_width=True, on_click=_act, args=(ctx, "save", title, show))
    with b:
        st.button("Seen", key=f"seen_tv_{slot}_{title}", use_container_width=True, on_click=_act, args=(ctx, "seen", title, show))
    return True


def _picks_for(ctx, acted):
    """The ranked shows this search calls for (SEARCH_RULE): fans of the searched movie in the movie
    states, otherwise fans of every movie you love. Same tested model either way."""
    src = ctx.get("like_source")
    if src:
        return tv.viewer_shows([(src, "favorite")], exclude=acted), src.get("title")
    return tv.viewer_shows(ctx["signals"](), exclude=acted), None


@st.fragment
def render_shows(ctx, count):
    """`count` cards (4 per line) of the viewer's best shows. A tap here reruns only this row.
    The row, heading included, appears only when at least one show fits: never an empty row."""
    ss = st.session_state
    acted = set(ss.saved) | set(ss.seen) | set(ss.dismissed) | set(ss.get("disliked") or ())
    picks, anchor = _picks_for(ctx, acted)
    spec = ctx.get("spec") or {}
    if not picks:
        return
    # Fetch the first dozen shows' details at once instead of one by one, so the row fills fast
    # and a slow TMDB answer for one show can't leave the row with a single card.
    from concurrent.futures import ThreadPoolExecutor
    from src.ui.mood_time import fits
    # Every lookup happens here, in parallel, once: the loop below never waits on TMDB again, so one slow or
    # rate-limited answer can't stall the row show by show (each retry used to wait in line).
    with ThreadPoolExecutor(max_workers=8) as pool:
        info_of = dict(zip([e[0] for e in picks[:24]], pool.map(lambda e: tv.details(e[0]), picks[:24])))
    # Decide what fits before drawing anything, so a search with no matching shows hides the whole row.
    chosen = []
    for entry in picks[:24]:
        if len(chosen) >= count * 2:     # a few spares, so your services can lead without emptying the row
            break
        info = info_of.get(entry[0])
        if not info or not tv.matches_mood(info, spec.get("mood", "")):
            continue
        if not fits(info.get("episode_runtime"), spec, show=True):
            continue
        if tv.avoids(info, ctx.get("avoid_terms") or [], spec.get("avoid") or []):   # "Nothing too violent" for shows
            continue
        chosen.append(entry)
    if not chosen:
        return
    services = list(ss.get("streaming_services") or [])
    if services and len(chosen) > 1:
        # Same gentle preference as the movie rows: among the shows that fit, ones on your services go first;
        # the model's order holds within each group.
        from src.ui.watch import movie_on_services
        def _on(entry):
            info = info_of.get(entry[0]) or {}
            try:
                return movie_on_services(tv.show_watch(info["tmdb_id"]), services) if info.get("tmdb_id") else False
            except Exception:
                return False
        with ThreadPoolExecutor(max_workers=8) as pool:       # where-to-watch for every candidate at once
            on_map = dict(zip([e[0] for e in chosen], pool.map(_on, chosen)))
        chosen = sorted(chosen, key=lambda e: not on_map.get(e[0]))
    chosen = chosen[:count]
    words = ctx.get("search_words") or ""
    if anchor:
        note = f"Shows loved by fans of {anchor}" + (f" · {words}" if words else "")
    elif words:
        # Moods are tested on movies only (data/mood_confirm.json); for shows a mood is a plain word match.
        note = f"Matching {words} by genre and keywords"
    else:
        note = "Shows loved by fans of the movies you love"
    st.markdown('<div class="showroom-row showroom-row-header"><div class="showroom-row-title">Shows for You</div>'
                f'<div class="row-model-note">{html.escape(note)}</div></div>', unsafe_allow_html=True)
    with st.container(key="showroom_swipe_tv"):    # same grid as the movie rows on every screen size
        cols = st.columns(4)
        shown = 0
        for entry in chosen:
            with cols[shown]:
                slot = st.empty()
                try:
                    with slot.container():
                        ok = _card(ctx, shown, entry)
                except Exception as exc:          # one bad show is skipped, never the whole row
                    if type(exc).__name__ in {"RerunException", "StopException"}:
                        raise
                    slot.empty()
                    ok = False
            if ok:
                shown += 1
