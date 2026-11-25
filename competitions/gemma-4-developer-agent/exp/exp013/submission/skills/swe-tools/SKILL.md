---
name: swe-tools
description: Scripts that locate the code an issue is about, print one function, and check an edit with the related tests. Run them directly with run_skill_script; no need to load this skill first.
---

Call `run_skill_script` with `skill_name="swe-tools"`.

- `file_path="scripts/find.py"`, `args={"terms": "literal1|literal2|..."}`: ranks the repository's files by how many of the issue's literals (names, messages, options) they contain. Prints definitions, the best source files with matching lines and their enclosing function, and related test files.
- `file_path="scripts/show.py"`, `args={"path": "src/pkg/mod.py", "symbol": "Class.method"}`: prints that function or class with line numbers. Without `symbol` it prints the file's outline with line ranges.
- `file_path="scripts/check.py"`, `args={}`: diff summary, stray untracked files, syntax check of edited files, then runs the test files related to the edited modules. Optional `args={"tests": "tests/test_a.py", "k": "keyword"}`.
