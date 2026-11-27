# gemma-4-developer-agent

- URL: https://www.kaggle.com/competitions/gemma-4-developer-agent
- Metric: resolution rate (share of tasks whose hidden tests pass after applying the patch)
- Deadline: entry and team merger 2026-11-25, final submission 2026-12-02 (23:59 UTC)

## Layout

```
gemma-4-developer-agent/
├── README.md        # overview and experiment log
├── notebooks/       # throwaway notebooks (EDA etc.)
└── exp/
    └── exp001/      # one experiment = one directory (copy to start the next)
        ├── build_submission.py  # validates submission/ and writes outputs/<exp>/submission.zip
        └── submission/          # agent config that is zipped
```

New experiment: `scripts/new_exp.sh gemma-4-developer-agent` (copies the latest exp and bumps the number)

## Experiment log

| exp | description | CV | Public LB | notes |
|-----|-------------|----|-----------|-------|
| exp001 | 31B single agent, no LoRA, no graph tools, 8 min / 28 calls | 8/30 | 0.17 | 409 s/task, over the ~350 s budget |
| exp002 | Kaggle L4x4 memory and speed test for LoRA training (bf16); 12k context ran out of memory | | | smoke only |
| exp003 | LoRA (nf4, r=16, alpha=16, native + external A, 6144 context) on exp001's config | 7/30 | no score | val_nll 0.471 to 0.361; 7 tasks hit the 80-turn limit |
| exp004 | exp003 with a 5 min cap to fit the 12 h limit (submitted only) | | 0.13 | exp003 timed out on Kaggle with 8 min per task |
| exp005 | exp001 with a 5 min cap and a prompt that edits early | 7/30 | 0.17 | 277 s/task; 18 tasks hit the time limit; same LB as exp001 within the 12 h limit |
| exp006 | exp005 with prompt rules to write code raw in tool arguments, an edit_file example and recovery from a missing old_string | 4/30 | | 283 s/task; 21 timeouts; edit_file calls losing old_string fell from 66 to 31 but fewer tasks got a working edit |
| exp007 | LoRA on clean edit steps (native, external A and B; 8192 context, histories trimmed) on exp005's config | 3/30 | | 278 s/task; 22 timeouts; no edit_file call lost old_string, yet only 3 of 18 patched tasks resolved; doubled `git grep` searching |
| exp008 | exp005 with thinking_budget 1024 instead of 4096 | 5/30 | | 289 s/task; 19 timeouts; no gain over exp005 |
| exp009 | exp005 with thinking_budget 512 | 5/30 | | 251 s/task; timeouts fell from 18 to 11 and turns over 1,500 tokens from 11 to 1, but resolved did not rise; the ~250 s stalls were not thinking but a hung command (see below) |
| exp010 | exp005 with a 60 s command timeout instead of 240 s | 6/30 | | v4: exp005 7/30 on the same run. Only rich_4006 hit the limit (twice), and it still made no patch, as exp005 did with its own `timeout 5s`; the other flips (+1, -2) are run-to-run noise. Kept as a safeguard, not a gain |
| exp011 | exp005 with a literal Requirements block before editing, one check with the issue's example and the module's tests, and no rewrite of a passing fix | 17/60 | | v11, 60 tasks: exp005 16/60 (7 + 9). +3/-2, p = 1.0, so no measurable gain. Requirements block written in 57/60 tasks; timeouts 37 to 33 and submits 19 to 24, but wrong-file patches rose 3 to 6 and scratch-only patches stayed (3 to 4, all `reproduce_issue.py`/`repro.py`) despite the rule |
| exp012 | LoRA by rejection-sampling fine-tuning on exp005's own resolved rollouts (4 samples of the non-validation fastapi and rich tasks, exact token ids; at most 2 per task; git-history rollouts dropped) on exp005's config | | | offline outcome-reward RL; validate on the 60 tasks against exp005 16/60 |
| exp013 | exp005 with an ADK skill (`skills/swe-tools`) whose scripts run in the sandbox through `run_skill_script`: `find.py` ranks files by the issue's literals with matching lines and enclosing functions, `show.py` prints one function or a file outline, `check.py` shows the diff, stray files and syntax errors and runs the edited modules' tests | | 0.15 | submitted without CV (9 of 58 vs exp005 10, noise); aims at the 33/60 timeouts by replacing several grep/read/test calls with one call each |

CV: `validate.py`, 30 public tasks (seed 42) on Kaggle 4x L4, tasks on Python 3.12. About a third of
edit_file calls in exp001 and exp005 lost `old_string`: tool results reach the model JSON-escaped, it
writes `\n` in new_string, and the broken string swallows the next argument.

v3 CV from exp006 to exp009 is biased against them. ADK ran sync tools on the event loop, so when
rich_4006's repro hung for 240 s the three tasks beside it (rich_2725, fastapi_14964, fastapi_9555)
froze too. exp005's counted run had rich_4006 in another batch and solved fastapi_9555. On the other
26 tasks: exp005 6, exp006 4, exp007 3, exp008 5, exp009 5. v4 runs sync tools in threads.
In v4 fastapi_9555 resolved again beside rich_4006, and no turn stalled without thinking.
Identical configs flip 2 to 3 of 30 tasks between runs (exp005 v3 vs v4, and exp005 vs exp010 outside
rich_4006), so a difference of 1 or 2 resolved tasks is noise.

## Setup

The harness packages are not on PyPI. They come from the `metric/gemma-4-developer-agent-wheelhouse` dataset.

```bash
uv venv --python 3.13 .venv
W=data/harness_wheels
uv pip install --python .venv/bin/python $W/adk_submission-*.whl $W/adk_eval_core-*.whl litellm pandas networkx cachetools python-dotenv
uv pip install --python .venv/bin/python --no-deps $W/swegemma-*.whl
.venv/bin/python exp/exp001/build_submission.py
```

## Drive folder

On Colab, everything goes to `MyDrive/Colab Notebooks/Kaggle/gemma-4-developer-agent/`: `<exp>/` holds a training run's checkpoint, metrics and adapters, and `validate/` holds validation results.

## Validation on Colab

`notebooks/colab_validate.ipynb` (Colab A100) or `notebooks/kaggle/validate` (Kaggle 4x L4, see below) compares experiments on the public tasks without using a Kaggle submission. On Colab, select an A100 runtime, set `EXPS = "exp001,exp003"` (the first is the baseline), and run all. Keep `ARGS = "--num-tasks 2"` to check the setup, then clear it for 30 tasks.

`validate.py` serves the official QAT model and every adapter with vLLM, then runs `swegemma eval --sandbox subprocess` through `swegemma_eval.py`, which adds the event compaction and prompt caching that scoring uses (without them, long sessions fail with `ContextWindowExceededError`) and runs sync tools in threads so that a hung command does not stall the other tasks. It takes limits from each `eval_config.yaml` and each adapter from `<exp>/<adapter>/` (or `<exp>/<adapter>.zip`) in the Drive folder. Results go to `validate/v4_seed<seed>/` in the Drive folder, and running again skips finished tasks.

Before any model runs, each sampled task is run with its reference patch (a stand-in model applies it), and tasks that fail even then are replaced by the next ones: the local sandbox lacks some test dependencies of the official image (for example `inline_snapshot`, or the `pygments` version that `rich` tests expect).

Trust the difference between experiments rather than the absolute rate: this differs from scoring in network access and memory limits (and, on Colab, in GPU layout). `psf/requests` tasks are excluded because their tests need `pytest-httpbin`, which the published wheels do not include.

## LoRA training on Colab (exp003)

Use `notebooks/colab_runner.ipynb` on an A100 runtime with `KAGGLE_API_TOKEN` in Colab Secrets. Set `COMPETITION = "gemma-4-developer-agent"` and `EXP = "exp003"`, then run all. The default arguments train with `--max-context 6144 --time-limit-hours 10`; use `ARGS = "--smoke"` to measure speed and memory only. L4 (22 GiB) is too small: every step of a real run ran out of memory, so the script refuses GPUs under 30 GiB.

The `.skip_download` file stops the runner from downloading the full competition data (about 22 GB), so `train.py` fetches only what it needs.

Running again resumes from `checkpoint.pt` on Drive. Training data comes from `dmitriigluzdov/gemma-4-serving-and-lora-verification-kit` (CC BY 4.0).

## Kaggle 4x L4 (when Colab compute units run out)

Kaggle offers 4x L4 (the scoring hardware) only to kernels without internet, so everything comes from attached inputs. The kernels run as private scripts on the competition's Docker image (`kernel-metadata.json`), which has Python 3.12 and torch 2.10, the version the wheelhouse's vLLM needs. They count against the weekly Kaggle GPU quota, a session ends after 12 hours, and the 4x L4 queue can take an hour or more to start.

- Code: `scripts/kaggle_code.sh` uploads the committed `src/` and `competitions/` to the private dataset `kaggle-ws-code`. Run it after every commit that a kernel should use.
- Evaluation environment: `kaggle_env.py` uploads the evaluation wheels, resolved for Linux and Python 3.12 with the same cutoff as Colab, to the private dataset `kaggle-ws-eval-wheels`. Run it again only when `EVAL_PACKAGES` changes. Tasks run on Python 3.12 here, while the scoring sandbox runs 3.13: Kaggle never finished creating a dataset that held a CPython 3.13 build.
- QAT model: `thomasplocher/gemma-4-31b-w4a16-ct-mirror`, whose `model.safetensors` and `tokenizer.json` match the Hugging Face sha256 (checked 2026-11-14).
- Training: edit `EXP` and `ARGS` in `notebooks/kaggle/train/run.py` (start with `--smoke`), then `uv run kaggle kernels push -p notebooks/kaggle/train`. transformers and bitsandbytes come from the wheelhouse; the nf4 model is split layer by layer over the four GPUs. Outputs go to `/kaggle/working/<exp>/`. To resume, attach the kernel's previous output as an input: `train.py` copies `<exp>/checkpoint.pt` and the files next to it from there.
- Validation: edit `ARGS` in `notebooks/kaggle/validate/run.py`, then `uv run kaggle kernels push -p notebooks/kaggle/validate`. vLLM runs on the image's Python with the wheelhouse installed and shards the model over the four GPUs (`--tensor-parallel-size 4`) as scoring does. Adapters come from any attached input holding `<exp>/<adapter>/` (the training kernel's output, or a dataset made from the Drive folder). Results go to `/kaggle/working/validate/`; attach the previous output to continue them.
