"""Build data/service_index.json: every movie each streaming service carries in the US.

    python tools/build_service_index.py

Uses TMDB's watch-provider data (JustWatch) through /discover/movie, one service at a time, up to TMDB's
500-page limit. Paid services count subscription ("flatrate") titles; the free service counts free and
ad-supported titles. Reads TMDB_BEARER_TOKEN from .streamlit/secrets.toml or the environment.
Run it weekly (or from a scheduled GitHub Action) so catalogs stay current.
"""
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ui.watch import STREAMING_SERVICES, _on_service  # noqa: E402


def token():
    t = os.environ.get("TMDB_BEARER_TOKEN", "")
    if not t:
        try:
            import tomllib
            t = tomllib.loads((ROOT / ".streamlit" / "secrets.toml").read_text()).get("TMDB_BEARER_TOKEN", "")
        except Exception:
            t = ""
    if not t:
        sys.exit("TMDB_BEARER_TOKEN not found in .streamlit/secrets.toml or the environment.")
    return t


def get(path, params, h, tries=6):
    """One TMDB request, retried with growing waits on a timeout, a dropped connection, rate limiting (429), or a
    server error (5xx). One slow answer used to stop the whole build (a single 20-second read timeout)."""
    last = None
    for attempt in range(tries):
        try:
            r = requests.get(f"https://api.themoviedb.org/3{path}", params=params, headers=h, timeout=30)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            last = e
            wait = min(60, 3 * 2 ** attempt)
            print(f"  TMDB didn't answer ({type(e).__name__}); retrying in {wait}s", flush=True)
            time.sleep(wait)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            last = requests.HTTPError(f"{r.status_code} from TMDB")
            time.sleep(min(60, 2 + 3 * attempt))
            continue
        r.raise_for_status()
        return r.json()
    raise SystemExit(f"TMDB kept failing after {tries} tries ({last}). Nothing was saved; run the same command again.")


def main():
    h = {"Authorization": f"Bearer {token()}", "accept": "application/json"}
    providers = get("/watch/providers/movie", {"watch_region": "US"}, h).get("results") or []
    out, counts = {}, {}
    for service in STREAMING_SERVICES:
        ids = [p["provider_id"] for p in providers if _on_service(p.get("provider_name", ""), service)]
        if not ids:
            print(f"{service}: no matching TMDB provider, skipped")
            continue
        free = service.startswith("Free")
        used = sorted({p.get("provider_name", "") for p in providers if p["provider_id"] in ids})
        base = {"watch_region": "US", "with_watch_providers": "|".join(map(str, ids)),
                "with_watch_monetization_types": "free|ads" if free else "flatrate", "sort_by": "popularity.desc"}

        def fetch(extra):
            got, page, pages = set(), 1, 1
            while page <= min(pages, 500):
                d = get("/discover/movie", {**base, **extra, "page": page}, h)
                pages = int(d.get("total_pages") or 1)
                got.update(int(m["id"]) for m in d.get("results") or [])
                page += 1
                time.sleep(0.03)
            return got, pages

        movies, pages = fetch({})
        if pages > 500:
            # TMDB stops at 500 pages (10,000 movies) per query, so big catalogs are fetched one release year at a time.
            for year in range(1900, dt.date.today().year + 2):
                got, _p = fetch({"primary_release_year": year})
                movies |= got
        out[service] = sorted(movies)
        counts[service] = len(movies)
        print(f"{service}: {len(movies):,} movies, from {', '.join(used)}", flush=True)
    data = {"built": dt.date.today().isoformat(), "region": "US", "source": "TMDB watch providers (JustWatch)",
            "counts": counts, "services": out}
    (ROOT / "data" / "service_index.json").write_text(json.dumps(data))
    print(json.dumps({"built": data["built"], "counts": counts}, indent=1))


if __name__ == "__main__":
    main()
