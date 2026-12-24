"""Remove stylesheet rules that can never match anything in the app.

    python tools/prune_css.py            # report only
    python tools/prune_css.py --write    # rewrite src/ui/styles.css

A selector is dead when it names a class or an st-key that appears nowhere in the app's code (Python, the
components' HTML) and nowhere in Streamlit's own frontend. A rule keeps its live selectors; a rule with none
left is removed. @keyframes and @font-face are never touched. Comments stay where they are.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSS = ROOT / "src" / "ui" / "styles.css"


def _sources():
    text = []
    for p in list(ROOT.glob("*.py")) + list((ROOT / "src").rglob("*.py")) + list((ROOT / "src").rglob("*.html")):
        text.append(p.read_text(errors="ignore"))
    return "\n".join(text)


def _streamlit_frontend():
    try:
        import streamlit
        static = Path(streamlit.__file__).parent / "static"
        return "\n".join(p.read_text(errors="ignore") for p in static.rglob("*.js"))
    except Exception:
        return ""


def _tokens(selector):
    """Custom names a selector depends on: st-key stems and class names."""
    selector = re.sub(r':not\((?:[^()]|\([^()]*\))*\)', '', selector)   # a missing name inside :not() still matches
    keys = re.findall(r'st-key-([A-Za-z0-9_\-]+)', selector)
    stripped = re.sub(r'\[[^\]]*\]', '', selector)
    classes = [c for c in re.findall(r'\.([A-Za-z_][A-Za-z0-9_\-]*)', stripped) if not c.startswith("st-key-")]
    return keys, classes


def _found(name, src, sep):
    """Found literally, or its stem without the last segment is (keys and classes built with f-strings,
    e.g. f"svc_tile_{'on_' if on else ''}{i}" makes svc_tile_on_3)."""
    if name in src:
        return True
    parts = name.rstrip(sep).split(sep)
    for k in range(len(parts) - 1, 0, -1):
        stem = sep.join(parts[:k]) + sep
        if len(stem) >= 5 and stem in src:
            return True
    return False


# Streamlit class names that older or newer Streamlit versions use (requirements allow a range), always kept.
_STREAMLIT_KEEP = ("stale-element",)


def make_is_dead(app_src, st_src):
    cache = {}
    st_src = st_src + " ".join(_STREAMLIT_KEEP)

    def dead(selector):
        if selector in cache:
            return cache[selector]
        keys, classes = _tokens(selector)
        out = False
        for k in keys:
            if not _found(k, app_src, "_"):
                out = True
        for c in classes:
            if not _found(c, app_src, "-") and c not in st_src:
                out = True
        cache[selector] = out
        return out
    return dead


def _split_selectors(sel):
    parts, depth, cur = [], 0, ""
    for ch in sel:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return parts


def _find_block_end(css, i):
    """css[i] == '{'; return the index of its matching '}' (comments and strings skipped)."""
    depth = 0
    n = len(css)
    while i < n:
        if css.startswith("/*", i):
            i = css.index("*/", i) + 2
            continue
        ch = css[i]
        if ch in "\"'":
            j = i + 1
            while j < n and css[j] != ch:
                j += 2 if css[j] == "\\" else 1
            i = j + 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError("unbalanced braces")


def prune(css, dead, stats):
    out, i, n = [], 0, len(css)
    while i < n:
        if css.startswith("/*", i):
            j = css.index("*/", i) + 2
            out.append(css[i:j])
            i = j
            continue
        if css[i].isspace() or css[i] == "}":
            out.append(css[i])
            i += 1
            continue
        brace = css.find("{", i)
        if brace == -1:
            out.append(css[i:])
            break
        head = css[i:brace]
        end = _find_block_end(css, brace)
        body = css[brace + 1:end]
        h = head.strip()
        if h.startswith("@media") or h.startswith("@supports"):
            inner = prune(body, dead, stats)
            if re.sub(r"/\*.*?\*/", "", inner, flags=re.S).strip():
                out.append(head + "{" + inner + "}")
            else:
                stats["media"] += 1
        elif h.startswith("@"):
            out.append(css[i:end + 1])
        else:
            sels = _split_selectors(head)
            live = [s for s in sels if not dead(s.strip())]
            if not live:
                stats["rules"] += 1
            else:
                stats["selectors"] += len(sels) - len(live)
                new_head = ",".join(live) if len(live) < len(sels) else head
                if len(live) < len(sels) and not new_head.endswith((" ", "\n")):
                    new_head = new_head.rstrip() + ""
                out.append(new_head + "{" + body + "}")
        i = end + 1
    return "".join(out)


def main():
    css = CSS.read_text()
    dead = make_is_dead(_sources(), _streamlit_frontend())
    stats = {"rules": 0, "selectors": 0, "media": 0}
    new = prune(css, dead, stats)
    new = re.sub(r"\n{3,}", "\n\n", new)
    print(f"dead rules removed: {stats['rules']}, dead selectors trimmed: {stats['selectors']}, "
          f"empty @media removed: {stats['media']}")
    print(f"size: {len(css):,} -> {len(new):,} characters")
    if "--write" in sys.argv:
        CSS.write_text(new)


if __name__ == "__main__":
    main()
