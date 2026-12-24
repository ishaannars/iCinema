"""Which movies each streaming service carries in the US, as one shared table for every user.

data/service_index.json is built by tools/build_service_index.py from TMDB's watch-provider data (JustWatch):
for each service, every movie it streams (subscription, or free with ads for the free services). Building it
once and sharing it means a Profile visit needs no per-user lookups at all, so it stays instant with many
users; a scheduled job (weekly) keeps it fresh as catalogs rotate.
"""
import json
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "data" / "service_index.json"


@lru_cache(maxsize=1)
def _load():
    if not PATH.exists():
        return None
    try:
        d = json.loads(PATH.read_text())
        return {s: set(int(i) for i in ids) for s, ids in (d.get("services") or {}).items()}, d.get("built", "")
    except (ValueError, TypeError):
        return None


def available():
    return _load() is not None


def built():
    d = _load()
    return d[1] if d else ""


def carries(service, tmdb_id):
    d = _load()
    return bool(d and tmdb_id and int(tmdb_id) in d[0].get(service, set()))


def catalog_size(service):
    d = _load()
    return len(d[0].get(service, set())) if d else 0


def any_service_ids(exclude_free=True):
    """Every TMDB id on at least one service (the paid ones unless exclude_free is False)."""
    d = _load()
    if not d:
        return set()
    return set().union(*[ids for s, ids in d[0].items() if not (exclude_free and s.startswith("Free"))])
