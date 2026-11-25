"""Rank the repository's files by how many of the issue's literals they contain.

Usage: find.py --terms "name1|name2|error message"
Prints where each term is defined, the best-matching source files with their matching
lines and enclosing function, and the most related test files.
"""

import argparse
import math
import os
import re
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
from _common import clip, git, is_test_path, read_lines, repo_root  # noqa: E402

MAX_HITS_PER_TERM = 400
TOP_FILES = 8
LINES_PER_FILE = 5
DEF_RE = re.compile(r"^\s*(?:async\s+def|def|class)\s+(\w+)")


def enclosing(lines: list[str], lineno: int) -> str:
    """Name of the def/class that contains 1-based line `lineno`, with its line number."""
    indent = len(lines[lineno - 1]) - len(lines[lineno - 1].lstrip())
    names = []
    for i in range(lineno - 1, -1, -1):
        line = lines[i]
        if not line.strip():
            continue
        ind = len(line) - len(line.lstrip())
        m = DEF_RE.match(line)
        if m and ind < indent:
            names.append(f"{m.group(1)}@{i + 1}")
            indent = ind
            if ind == 0:
                break
    return ".".join(reversed(names)) or "<module>"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--terms", required=True, help="literals separated by |")
    args, extra = parser.parse_known_args()
    raw = args.terms + ("|" + "|".join(extra) if extra else "")
    terms = [t.strip().strip("`'\"") for t in raw.split("|")]
    terms = list(dict.fromkeys(t for t in terms if len(t) >= 3))[:12]
    if not terms:
        sys.exit("error: give at least one term of 3+ characters, separated by |")

    root = repo_root()
    hits: dict[str, dict[str, list[int]]] = {}
    definitions = []
    counts = {}
    for term in terms:
        out = git(root, "grep", "-n", "-I", "-F", "--full-name", "-e", term, "--", ".")
        rows = out.splitlines()
        counts[term] = len(rows)
        for row in rows[:MAX_HITS_PER_TERM]:
            path, _, rest = row.partition(":")
            num, _, text = rest.partition(":")
            if not num.isdigit():
                continue
            hits.setdefault(path, {}).setdefault(term, []).append(int(num))
            if path.endswith(".py") and re.match(
                rf"^\s*(?:async\s+def|def|class)\s+{re.escape(term)}\b|^{re.escape(term)}\s*[:=]", text
            ):
                definitions.append(f"{path}:{num}: {clip(text.strip())}")

    print("term counts: " + ", ".join(f"{t!r}={counts[t]}" for t in terms))
    if not hits:
        print("No file contains any term. Try shorter or different literals.")
        return
    if definitions:
        print("\n== definitions ==")
        for d in definitions[:15]:
            print(d)

    def score(path: str) -> float:
        matched = hits[path]
        s = 10 * len(matched) + sum(math.log1p(len(v)) for v in matched.values())
        if path.endswith(".py"):
            s += 3
        elif path.endswith(".pyi"):
            s -= 2
        if path.lower().startswith(("doc", "changelog", "changes", "readme", "news", "release")):
            s -= 8
        return s

    ranked = sorted(hits, key=score, reverse=True)
    source = [p for p in ranked if not is_test_path(p)][:TOP_FILES]
    tests = [p for p in ranked if is_test_path(p)][:4]

    print("\n== source files (best first) ==")
    for path in source:
        matched = hits[path]
        print(f"\n{path}  [terms: {', '.join(sorted(matched))}]")
        lines = read_lines(root, path)
        shown = sorted({n for v in matched.values() for n in v})
        for n in shown[:LINES_PER_FILE]:
            where = enclosing(lines, n) if path.endswith(".py") and n <= len(lines) else ""
            text = lines[n - 1] if n <= len(lines) else ""
            print(f"  {n}: {clip(text.strip(), 120)}" + (f"   (in {where})" if where else ""))
        if len(shown) > LINES_PER_FILE:
            print(f"  ... {len(shown) - LINES_PER_FILE} more matching lines")

    if tests:
        print("\n== related test files ==")
        for path in tests:
            print(f"{path}  [terms: {', '.join(sorted(hits[path]))}]")


if __name__ == "__main__":
    main()
