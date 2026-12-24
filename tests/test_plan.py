"""Your Best Plan: exact search over service mixes; only real improvements are shown."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.plan import best_plans  # noqa: E402

T = {"Netflix": set("abcdefgh"), "HBO Max": set("ijklm"), "Peacock": set("abnopq"), "Prime Video": set("ijklmr")}
P = {"Netflix": 8.99, "HBO Max": 10.99, "Peacock": 12.99, "Prime Video": 8.99}


def test_finds_cheaper_mix_that_keeps_every_match():
    plans, cov0, cost0 = best_plans(T, P, ["Netflix", "HBO Max"])
    assert cov0 == 13 and cost0 == 19.98
    less = [p for p in plans if p["kind"] == "less"][0]
    assert set(less["services"]) == {"Netflix", "Prime Video"} and less["matches"] >= 13 and less["save"] == 2.0


def test_no_plan_when_nothing_improves():
    plans, _c, _p = best_plans({"Netflix": set("abc")}, {"Netflix": 8.99}, ["Netflix"])
    assert plans == []


def test_more_for_same_money():
    t = {"A": set("ab"), "B": set("cdefg"), "C": set("a")}
    p = {"A": 10.0, "B": 10.0, "C": 5.0}
    plans, cov0, cost0 = best_plans(t, p, ["A"])
    more = [x for x in plans if x["kind"] == "more"][0]
    assert more["services"] == ["B"] and more["more"] == 3


def test_prices_match_the_app_service_names():
    from src.service_prices import from_price
    from src.ui.watch import STREAMING_SERVICES
    paid = [s for s in STREAMING_SERVICES if not s.startswith("Free")]
    assert all(from_price(s) is not None for s in paid), [s for s in paid if from_price(s) is None]
    assert from_price("Max") == 10.99 and from_price("Max", ads=False) == 18.49 and from_price("HBO Max") == 10.99


def test_service_index_loader_is_safe_without_data():
    from src import service_index as six
    assert isinstance(six.available(), bool)
    assert six.carries("Netflix", 0) is False


def test_add_on_channels_and_stores_never_count_as_the_service():
    from src.ui.watch import _on_service
    assert _on_service("Apple TV", "Apple TV+") and _on_service("Apple TV+", "Apple TV+")
    assert not _on_service("Starz Apple TV Channel", "Apple TV+") and not _on_service("Apple TV Store", "Apple TV+")
    assert not _on_service("Paramount+ Amazon Channel", "Paramount+") and _on_service("Paramount Plus", "Paramount+")
    assert _on_service("Amazon Prime Video", "Prime Video") and _on_service("Amazon Prime Video with Ads", "Prime Video")
    assert _on_service("The Roku Channel", "Free (Tubi, Pluto & more)") and _on_service("Netflix", "Netflix")


def test_free_tiers_and_cable_apps_never_count_as_the_paid_service():
    from src.ui.watch import _on_service
    assert not _on_service("Amazon Prime Video Free with Ads", "Prime Video")
    assert _on_service("Amazon Prime Video Free with Ads", "Free (Tubi, Pluto & more)")
    assert _on_service("Amazon Prime Video with Ads", "Prime Video")
    assert not _on_service("DisneyNOW", "Disney+") and _on_service("Disney Plus", "Disney+")
