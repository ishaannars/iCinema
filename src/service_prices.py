"""Starting monthly prices (US, lowest plan) used only as a default when you haven't entered your own.

Source: StreamingPriceTracker's US comparison, November 2026 (Prime Video, Paramount+ and Netflix from $8.99;
HBO Max from $10.99; Disney+ and Hulu from $12.49; Peacock from $12.99; Apple TV $14.99). Prices change often
and bundles or phone plans can make a service $0, so the page labels these "from" prices and lets you enter yours.
"""
AS_OF = "Nov 2026"
FROM_PRICE = {
    "Netflix": 8.99,
    "HBO Max": 10.99,
    "Hulu": 12.49,
    "Prime Video": 8.99,
    "Disney+": 12.49,
    "Apple TV": 14.99,
    "Peacock": 12.99,
    "Paramount+": 8.99,
}


def from_price(name):
    """Starting price for a service name as the app spells it (matches on the first word, case-insensitive)."""
    key = str(name or "").casefold()
    for k, v in FROM_PRICE.items():
        if key.startswith(k.casefold().split()[0]):
            return v
    return None
