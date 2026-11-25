"""Helpers shared by the swe-tools scripts (standard library only).

The skill runner copies the scripts to a temporary directory and runs them there, so the
repository is not the current directory. The runner's own wrapper lives in the sandbox
work directory, which puts that directory at sys.path[0].
"""

import os
import subprocess
import sys

TEST_MARKERS = ("test", "tests", "testing", "conftest")


def repo_root() -> str:
    candidates = [sys.path[0] if sys.path else "", os.environ.get("PWD", ""), "/workspace"]
    for cand in candidates:
        if cand and os.path.isdir(cand):
            res = subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=cand, capture_output=True, text=True,
            )
            if res.returncode == 0:
                return res.stdout.strip()
    sys.exit("error: could not find the repository (tried " + ", ".join(c for c in candidates if c) + ")")


def git(root: str, *args: str, timeout: int = 60) -> str:
    res = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=timeout)
    return res.stdout


def is_test_path(path: str) -> bool:
    parts = path.lower().replace("\\", "/").split("/")
    name = parts[-1]
    if name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py":
        return True
    return any(p in TEST_MARKERS for p in parts[:-1])


def read_lines(root: str, path: str) -> list[str]:
    try:
        with open(os.path.join(root, path), encoding="utf-8", errors="replace") as f:
            return f.read().splitlines()
    except OSError:
        return []


def clip(text: str, width: int = 160) -> str:
    text = text.rstrip()
    return text if len(text) <= width else text[: width - 3] + "..."
