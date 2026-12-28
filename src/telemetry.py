"""Anonymous usage counts, sent to PostHog only when a key is configured.

What is sent: a random browser ID, the event type (visit, save, skip, seen, not_for_me), the row,
the card position, the love-chance band, and the model version. During the live interleaving test
(src/interleave.py) it also sends which ranker picked the card ("routed" or "knn") and a random
per-visit test ID. Never titles, names, emails, or
IP-based location. Viewers can turn it off in their Profile. Without POSTHOG_KEY in Streamlit
secrets nothing is sent and nothing breaks.
"""
import uuid
from functools import lru_cache

from src.secrets_util import safe_secret

ALLOWED = {"visit", "save", "skip", "seen", "not_for_me", "seen_loved", "seen_not_for_me", "interleave_shown"}
# Count-only events: no browser ID at all, just "+1" with the service name, so totals can never be tied to a
# person or device (aggregate consumer information). Sent only when the viewer has usage counts turned on.
COUNT_ONLY = {"worth_adding_tap", "service_added", "free_for_you_seen", "shared_link_opened"}
TEAMS = {"routed", "knn"}


@lru_cache(maxsize=1)
def _client():
    key = str(safe_secret("POSTHOG_KEY", "") or "").strip()
    if not key:
        return None
    try:
        from posthog import Posthog
    except ImportError:
        return None
    host = str(safe_secret("POSTHOG_HOST", "https://us.i.posthog.com") or "https://us.i.posthog.com")
    # flush_at=1: each event is sent right away on a background thread, so it shows in PostHog
    # within seconds and never slows the app down.
    return Posthog(key, host=host, disable_geoip=True, flush_at=1, flush_interval=0.5)


def anon_id(state):
    if not state.get("anon_id"):
        state["anon_id"] = uuid.uuid4().hex
    return state["anon_id"]


def track(state, event, row=None, position=None, top_pct=None, model_version=None, il_team=None, il_session=None):
    """Fire-and-forget. Any failure is swallowed, so analytics can never break the app."""
    if event not in ALLOWED or state.get("analytics_opt_out"):
        return
    client = _client()
    if client is None:
        return
    band = None
    if isinstance(top_pct, (int, float)):
        band = "top 1%" if top_pct <= 1 else "top 5%" if top_pct <= 5 else "top 20%" if top_pct <= 20 else "below top 20%"
    props = {"row": row, "position": position, "fit_band": band,
             "model_version": model_version, "$process_person_profile": False}
    if il_session:
        props["il_session"] = str(il_session)[:16]
        if il_team in TEAMS:
            props["il_team"] = il_team
    try:
        client.capture(distinct_id=anon_id(state), event=event, properties=props)
    except Exception:
        pass


def count(state, event, service=None):
    """+1 for an event, with no ID: the only thing recorded is the event and the service name."""
    if event not in COUNT_ONLY or state.get("analytics_opt_out"):
        return
    client = _client()
    if client is None:
        return
    try:
        client.capture(distinct_id="aggregate", event=event,
                       properties={"service": str(service or "")[:40], "$process_person_profile": False})
    except Exception:
        pass
