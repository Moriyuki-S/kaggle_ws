# Why submitted patches are wrong, and single-trajectory fixes

Researched 2026-11-24, after exp009 showed that fewer timeouts did not raise the resolved count.
Complements the other notes here; papers already covered there (ORACLE-SWE, Agentless, SWE-agent ACI) are not repeated.

## Our own failure breakdown (exp005, validation v4, 30 tasks, patches compared with the gold patch)

| Outcome | Tasks | Notes |
|---|---|---|
| Resolved | 7 | |
| No patch | 13 | ran out of time or calls while searching |
| Scratch files only | 3 | `repro.py`, `reproduce_issue.py`, `test_output.txt`; no source edit at all |
| Wrong file | 2 | fastapi_14583 (edited `_compat/v1.py`, gold in `dependencies/utils.py` and `routing.py`), fastapi_14978 |
| Right file, wrong fix | 5 | see below |

Right file, wrong fix:
- fastapi_14479: error message wording differs from the hidden test ("Query param ... must be of one of" vs "Query parameter ... must be one of").
- fastapi_14616: `Json in field.field_info.metadata` is always False (metadata holds instances); running the issue's example once would have shown it.
- fastapi_14964: warning raised in `__init__` instead of the `@deprecated` decorator the tests expect.
- fastapi_14986, fastapi_15800: fix is narrower than the gold patch (missed `openapi/docs.py`, docs_src).

exp010 on the same run: 6 resolved, 10 no patch, 11 right file wrong fix, 2 wrong file, 1 scratch only.

## Literature

- Failure modes of plausible-but-wrong patches, frontier models (243 failures, Verified): partial fix 21%, misunderstanding 18%,
  exact output/type mismatch 12%, wrong strategy 12%, following hints in the issue 11%, localization only 7%.
  One prompt sentence ("the issue may be incomplete; hidden tests probe wider boundaries") fixed a TypeError/ValueError case for all models (anecdotal).
  https://arxiv.org/pdf/2605.12270
- TRAJEVAL (AWS, 16,758 trajectories, SWE-Agent): Qwen3-32B failures are search 25.7%, read 9.4%, wrong edit location 27.3%, edit quality 37.6%.
  Within edit quality, "coherence collapse" (reaching the right spot, then overwriting or drifting) is 39.7% overall and 48.5% for Qwen3-32B;
  5 runs produced the exact gold patch mid-trajectory and later broke it. https://arxiv.org/pdf/2603.24631
- Successful runs touch the right file 92-97% of the time vs 59-81% for failed runs; failed runs are 18-83% longer. https://arxiv.org/html/2511.00197v1
- SWE-Bench Pro: removing explicit requirements and interfaces from the task drops GPT-5 from 25.9% to 8.4%; hidden tests are strict about names. https://arxiv.org/html/2509.16941v2
- TDAD: giving a map of related existing tests cut regressions from 6.08% to 1.82% (Qwen3-Coder-30B, Qwen3.5-35B-A3B); a generic "do TDD" instruction made them worse (9.94%). https://arxiv.org/abs/2603.17973
- Prompting agents to write new tests: 0 to -2.6 pt, not significant; fewer tests saved 24-35% of calls. https://arxiv.org/html/2602.07900v2
- 19 agents (correlation only): patching within the first 10 steps correlates with failure (rho -0.78); context gathering before the first edit (+0.68) and share of verification steps (+0.50) correlate with success; strong agents first edit around step 9. https://arxiv.org/html/2604.02547v1
- Free-form self-refine slightly hurt mini-SWE-agent (RETRACE, https://arxiv.org/pdf/2608.08950); review gains need trained or stronger reviewers (https://swe-lego.github.io/SWE-Review/).
- Issue-mentioned file names are related files, not necessarily the edit target (CoSIL, https://arxiv.org/html/2503.22424v2).
- Gemma 4 31B: no public SWE-bench number. Anecdotes: stops emitting thoughts after the first tool call; repeats broken tool calls under load (https://huggingface.co/google/gemma-4-31B-it/discussions/115).

## Interventions that fit 5 min / 28 calls / prompt only (ranked)

1. Before the first edit, write a 3-5 line requirement list as visible text: names, exception types, messages and argument names copied literally from the issue; sibling functions and every code path the issue implies (query, header, cookie, form); do not follow workaround suggestions in the issue.
2. After editing, run the issue's example once with `python -c` and the related existing test file once (`pytest tests/test_x.py -x -q`). Fix at most once, then submit. Do not write new test files.
3. Freeze a fix that passes; rewrite the same spot at most once (coherence collapse).
4. Localize from identifiers and tracebacks in the issue with one `grep -rn`; treat named files as hypotheses; cap search before the first edit.
5. Never write files under /workspace other than source edits (3 of 10 wrong patches were scratch files only).
