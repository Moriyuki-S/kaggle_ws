"""Print the source of one function or class, or the outline of a Python file.

Usage: show.py --path src/pkg/mod.py --symbol ClassName.method
       show.py --path src/pkg/mod.py            (outline with line ranges)
Symbols may be given without the class part; every match is printed.
"""

import argparse
import ast
import os
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
from _common import read_lines, repo_root  # noqa: E402

MAX_LINES = 160


def walk(node, prefix=""):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = f"{prefix}{child.name}"
            yield name, child
            yield from walk(child, name + ".")


def start_line(node) -> int:
    return min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True)
    parser.add_argument("--symbol", default="")
    args, _ = parser.parse_known_args()

    root = repo_root()
    path = args.path
    if path.startswith("/workspace/"):
        path = path[len("/workspace/"):]
    lines = read_lines(root, path)
    if not lines:
        sys.exit(f"error: cannot read {path}")
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError as e:
        sys.exit(f"error: {path} does not parse: {e}")
    nodes = list(walk(tree))

    if not args.symbol:
        print(f"{path}: {len(lines)} lines")
        for name, node in nodes:
            depth = name.count(".")
            if depth > 1:
                continue
            kind = "class" if isinstance(node, ast.ClassDef) else "def"
            print(f"{'  ' * depth}{kind} {name.split('.')[-1]}  {start_line(node)}-{node.end_lineno}")
        return

    want = args.symbol.strip()
    matches = [(n, nd) for n, nd in nodes if n == want or n.endswith("." + want)]
    if not matches:
        close = [n for n, _ in nodes if want.split(".")[-1].lower() in n.lower()][:15]
        sys.exit(f"error: no symbol {want!r} in {path}. Similar: {', '.join(close) or 'none'}")
    budget = MAX_LINES
    for name, node in matches:
        a, b = start_line(node), node.end_lineno
        print(f"== {path}:{a}-{b}  {name}")
        end = min(b, a + budget - 1)
        for i in range(a, end + 1):
            print(f"{i:5d}  {lines[i - 1]}")
        if end < b:
            print(f"... truncated; read lines {end + 1}-{b} with read_file if needed")
        budget -= end - a + 1
        if budget <= 0:
            break


if __name__ == "__main__":
    main()
