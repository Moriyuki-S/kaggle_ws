"""Check the current edit: diff summary, stray files, syntax, and the related tests.

Usage: check.py [--tests "tests/test_a.py|tests/test_b.py"] [--k keyword]
Without --tests it picks test files for the changed modules itself.
"""

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
from _common import clip, git, is_test_path, repo_root  # noqa: E402

TEST_TIMEOUT = 110
TAIL = 35


def changed_files(root: str) -> tuple[list[str], list[str]]:
    modified, untracked = [], []
    for row in git(root, "status", "--porcelain", "--untracked-files=all").splitlines():
        status, path = row[:2], row[3:].strip().strip('"')
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if status == "??":
            name = os.path.basename(path)
            if "__pycache__" not in path and not name.startswith(".adk_exec_") and not path.endswith((".pyc", ".egg-info")):
                untracked.append(path)
        else:
            modified.append(path)
    return modified, untracked


def related_tests(root: str, sources: list[str]) -> list[str]:
    tracked = [p for p in git(root, "ls-files").splitlines() if p.endswith(".py") and is_test_path(p)]
    found: list[str] = []
    for src in sources:
        mod = os.path.splitext(os.path.basename(src))[0]
        if mod == "__init__":
            mod = os.path.basename(os.path.dirname(src))
        exact = [p for p in tracked if os.path.basename(p) in (f"test_{mod}.py", f"{mod}_test.py")]
        if not exact:
            exact = [p for p in tracked if mod.lower() in os.path.basename(p).lower()][:2]
        if not exact and mod:
            out = git(root, "grep", "-l", "-w", "-F", "-e", mod, "--", *tracked[:2000]) if tracked else ""
            exact = out.splitlines()[:2]
        if not exact:
            parts = src.replace("\\", "/").split("/")
            pkg = next((d for d in parts[:-1] if d not in ("src", "lib", "")), "")
            if pkg:
                out = git(root, "grep", "-l", "-w", "-F", "-e", pkg, "--", *tracked[:2000]) if tracked else ""
                exact = out.splitlines()[:1]
        for p in exact[:2]:
            if p not in found:
                found.append(p)
    return found[:3]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests", default="")
    parser.add_argument("--k", default="")
    args, _ = parser.parse_known_args()

    root = repo_root()
    modified, untracked = changed_files(root)
    sources = [p for p in modified + untracked if p.endswith(".py") and not is_test_path(p)]

    print("== diff ==")
    stat = git(root, "diff", "--stat").strip()
    print(stat or "(no tracked file changed)")
    if not any(not is_test_path(p) for p in modified):
        print("WARNING: no source file is edited yet. A patch without a source edit always fails.")
    if untracked:
        print("UNTRACKED files (they become part of the patch; delete them unless the fix needs them):")
        for p in untracked:
            print("  " + p)

    bad = False
    for p in sources:
        try:
            with open(os.path.join(root, p), encoding="utf-8") as f:
                compile(f.read(), p, "exec")
        except SyntaxError as e:
            bad = True
            print(f"SYNTAX ERROR {p}:{e.lineno}: {e.msg}: {clip(e.text or '')}")
        except OSError:
            pass
    if bad:
        print("Fix the syntax error before anything else.")
        return

    tests = [t.strip() for t in args.tests.split("|") if t.strip()] or related_tests(root, sources)
    if not tests:
        print("\n== tests ==\nNo related test file found; check the behaviour with python -c instead.")
        return
    cmd = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "--no-header", *tests]
    if args.k:
        cmd += ["-k", args.k]
    print("\n== tests ==\n$ " + " ".join(cmd[1:]))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    try:
        res = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=TEST_TIMEOUT, env=env)
        out = (res.stdout + res.stderr).strip().splitlines()
        print("\n".join(clip(line, 200) for line in out[-TAIL:]))
        print(f"(exit code {res.returncode})")
    except subprocess.TimeoutExpired:
        print(f"tests timed out after {TEST_TIMEOUT}s; pass a narrower --k keyword")


if __name__ == "__main__":
    main()
