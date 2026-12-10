"""Monthly US prices used as defaults when you haven't entered your own: each service's lowest plan with ads,
and its standard plan without ads (the one switch in Edit Your Prices picks which).

Source: StreamingPriceTracker's US comparison, late November 2026 (with ads / no ads): Netflix $8.99 / $19.99,
HBO Max $10.99 / $18.49, Hulu $12.49 / $21.49, Disney+ $12.49 / $21.49, Prime Video $8.99 / $13.98 (standalone
plus ad-free add-on), Paramount+ $8.99 / $13.99, Peacock $12.99 / $19.99, Apple TV $14.99 (no ads only).
Other sources differ by up to a dollar, bundles and phone plans can make a service $0, and prices change,
so the page labels these "from" and your own price always wins.
"""
AS_OF = "Nov 2026"
PRICES = {   # app service name -> (with ads, no ads)
    "Netflix": (8.99, 19.99),
    "Max": (10.99, 18.49),
    "Hulu": (12.49, 21.49),
    "Prime Video": (8.99, 13.98),
    "Disney+": (12.49, 21.49),
    "Apple TV+": (14.99, 14.99),
    "Peacock": (12.99, 19.99),
    "Paramount+": (8.99, 13.99),
}
ALIASES = {"hbo max": "Max", "max": "Max", "apple tv": "Apple TV+", "apple tv+": "Apple TV+"}


def _key(name):
    n = str(name or "").strip()
    return n if n in PRICES else ALIASES.get(n.casefold())


def from_price(name, ads=True):
    """Starting monthly price for a service (with ads by default, or the ad-free plan); None if unknown."""
    k = _key(name)
    if not k:
        return None
    with_ads, no_ads = PRICES[k]
    return with_ads if ads else no_ads
