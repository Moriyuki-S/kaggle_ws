"""Rejection-sampling fine-tuning (RFT): train a LoRA on exp005's own successful rollouts.

exp005 ran the non-validation fastapi and rich tasks four times each (validate.py --offset 60
--samples 4), and a proxy saved the exact prompt and sampled token ids of every model call.
Calls from rollouts whose patch resolved the task are the training steps: the served model's
own thoughts and tool calls, in the context it actually saw, including compaction. This is the
offline form of outcome-reward RL (filtered behaviour cloning); EntroPO and SWE-Gym report gains
from on-policy data where imitation of other models gave none (exp003, exp007).

Rollouts that read git history are dropped: the hidden tasks have no future commits to find.
At most MAX_PER_TASK resolved rollouts per task are kept, the ones with the fewest calls, so
that easy tasks solved in every sample do not dominate. Validation holds out whole tasks.

The checkpoint is loaded in nf4: on one GPU of 30 GiB or more (Colab A100), or split layer by
layer across several smaller ones (Kaggle 4x L4). The adapter is served later on the official
QAT checkpoint through vLLM. Progress is checkpointed so a new session can resume.

Run through notebooks/kaggle/train with the gemma-4-validate output attached, or pass
--rollouts-dir and --tasks with the downloaded rollouts.
"""

import argparse
import gzip
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn

SEED = 42
R = 16
ALPHA = 16
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
TIERS = ("rollout",)
LEARNING_RATE = 1e-4
GRAD_ACCUM = 8
WARMUP_STEPS = 5
CHECKPOINT_EVERY = 5
EVAL_EVERY = 25
VAL_REPO_FRACTION = 0.1
MAX_VAL_STEPS = 16
VAL_TASK_FRACTION = 0.1
MAX_PER_TASK = 2
ROLLOUTS = "validate/v4_seed42/rollouts/exp005"
GIT_HISTORY_RE = re.compile(r"git\s+(log|show|reflog|fsck|rev-list)|--all\b")
MODEL_TURN = "<|turn>model\n"
SMOKE_LENGTHS = (3072, 4096, 5120, 6144, 8192)

SERVED_MODEL = "gemma-4-31b-it-qat-w4a16-ct"
KEY_PREFIX = "base_model.model.model.language_model."
LAYER_RE = re.compile(r"layers\.(\d+)\.self_attn\.([qkvo]_proj)$")


EXP_DIR = Path(__file__).resolve().parent
EXP = EXP_DIR.name
COMPETITION = EXP_DIR.parents[1].name
SAMPLE_ADAPTER = "sample_submission/adapters/main_lora/adapter_model.safetensors"
PACKAGES = ("transformers==5.13.1", "bitsandbytes", "accelerate", "huggingface_hub")
# A single GPU needs this much; smaller GPUs need this much in total, as the model is split.
MIN_GPU_GIB = 30
MIN_DISK_GIB = 75
KAGGLE_MODEL = "gemma-4"  # google/gemma-4/Transformers/gemma-4-31b-it in kernel-metadata.json
# Kaggle 4x L4 has no internet: these come from the competition's wheelhouse dataset instead.
WHEELHOUSE = "gemma-4-developer-agent-wheelhouse"
WHEELHOUSE_PACKAGES = ("transformers", "tokenizers", "safetensors", "bitsandbytes")


def gpu_gibs() -> list[float]:
    count = torch.cuda.device_count()
    return [torch.cuda.get_device_properties(i).total_memory / 2**30 for i in range(count)]


def check_gpus() -> None:
    gibs = gpu_gibs()
    if not gibs:
        raise SystemExit("No GPU: select a Colab A100 or a Kaggle L4x4 machine.")
    name = torch.cuda.get_device_properties(0).name
    print(f"GPU: {len(gibs)}x {name} {min(gibs):.0f} GiB", flush=True)
    if max(gibs) < MIN_GPU_GIB and sum(gibs) < 2 * MIN_GPU_GIB:
        raise SystemExit(f"{len(gibs)}x {name} is too small for the nf4 model.")


def prepare_kaggle() -> tuple[Path, Path]:
    """Install packages offline and gather the attached inputs (notebooks/kaggle/train)."""
    from kaggle_ws import kaggle_input

    check_gpus()
    if os.environ.get("WHEELHOUSE_INSTALLED") != "1":
        wheels = [
            wheel
            for name in WHEELHOUSE_PACKAGES
            for wheel in sorted(kaggle_input(WHEELHOUSE).rglob(f"{name}-*.whl"))
        ]
        if len(wheels) != len(WHEELHOUSE_PACKAGES):
            raise SystemExit(f"Attach metric/{WHEELHOUSE}; found {wheels}")
        command = [sys.executable, "-m", "pip", "install", "-q", "--no-deps", *map(str, wheels)]
        subprocess.run(command, check=True)
        # safetensors is already imported at its old version: start again with the new ones.
        os.environ["WHEELHOUSE_INSTALLED"] = "1"
        os.execv(sys.executable, [sys.executable, *sys.argv])
    configs = sorted(kaggle_input(KAGGLE_MODEL).rglob("config.json"))
    configs = [p for p in configs if "gemma-4-31b-it" in str(p) and "qat" not in str(p)]
    if len(configs) != 1:
        raise SystemExit(f"Attach google/gemma-4/Transformers/gemma-4-31b-it; found {configs}")
    data_dir = Path("/tmp/lora")
    sample = data_dir / SAMPLE_ADAPTER
    if not sample.exists():
        sample.parent.mkdir(parents=True, exist_ok=True)
        sample.symlink_to(kaggle_input(COMPETITION) / SAMPLE_ADAPTER)
    return configs[0].parent, data_dir


def resume_from_inputs(output_dir: Path) -> None:
    """A Kaggle session cannot see the previous one, unless its output is attached as input."""
    from kaggle_ws import find_kaggle_inputs

    if (output_dir / "checkpoint.pt").exists():
        return
    found = find_kaggle_inputs(f"{EXP}/checkpoint.pt")
    if found:
        print(f"copying the previous run from {found[0].parent}", flush=True)
        shutil.copytree(found[0].parent, output_dir, dirs_exist_ok=True)


def prepare_colab(data_root: Path) -> tuple[Path, Path]:
    """Check the machine, then install packages and download only what training needs."""
    check_gpus()
    disk_gib = shutil.disk_usage("/content").free / 2**30
    print(f"free disk: {disk_gib:.0f} GiB", flush=True)
    model_dir = Path("/content/model")
    if not (model_dir / "config.json").exists() and disk_gib < MIN_DISK_GIB:
        raise SystemExit(f"The checkpoint needs about 63 GB of disk; {disk_gib:.0f} GiB is free.")

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)
    from huggingface_hub import snapshot_download

    snapshot_download(
        "google/gemma-4-31b-it",
        allow_patterns=["*.json", "*.jinja", "*.safetensors"],
        local_dir=model_dir,
    )
    data_dir = data_root / "lora"
    data_dir.mkdir(parents=True, exist_ok=True)
    if not any(data_dir.rglob("adapter_model.safetensors")):
        command = ["kaggle", "competitions", "download", COMPETITION]
        command += ["-f", SAMPLE_ADAPTER, "-p", str(data_dir), "-q"]
        subprocess.run(command, check=True)
    return model_dir, data_dir


class LoraLinear(nn.Module):
    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(R, base.in_features, device=device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, R, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = ALPHA / R

    def forward(self, x):
        delta = x @ self.lora_A.to(x.dtype).T @ self.lora_B.to(x.dtype).T
        return self.base(x) + delta * self.scaling


def load_model(model_dir: Path):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    # Split across GPUs only when needed: the layers then run one GPU at a time.
    device_map = {"": 0} if max(gpu_gibs()) >= MIN_GPU_GIB else "balanced"
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, quantization_config=quantization, device_map=device_map
    )
    if device_map == "balanced":
        devices = sorted({str(d) for d in model.hf_device_map.values()})
        print(f"model split across {devices}", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def fit_prompt(prompt: str, tokenizer, budget: int) -> list[int] | None:
    """Keep the system prompt and issue, then the latest tool calls that fit in budget tokens."""
    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if len(ids) <= budget:
        return ids
    head_end = prompt.find(MODEL_TURN)
    if head_end < 0:
        return None
    head_end += len(MODEL_TURN)
    head = tokenizer(prompt[:head_end], add_special_tokens=False)["input_ids"]
    cuts = [
        m.start() for m in re.finditer(re.escape("<|tool_call>"), prompt) if m.start() >= head_end
    ]
    low, high, best = 0, len(cuts) - 1, None
    while low <= high:  # the earliest cut whose tail still fits
        middle = (low + high) // 2
        tail = tokenizer(prompt[cuts[middle] :], add_special_tokens=False)["input_ids"]
        if len(head) + len(tail) <= budget:
            best, high = head + tail, middle - 1
        else:
            low = middle + 1
    return best


def read_rollouts(rollouts: Path, tasks_path: Path) -> list[dict]:
    """One record per (sample, task): its model calls in order and whether it resolved."""
    tasks = [json.loads(line) for line in tasks_path.read_text().splitlines()]
    heads = {t["instance_id"]: t["problem_statement"].strip()[:200] for t in tasks}
    trajectories: dict[tuple[str, str], dict] = {}
    unmatched = 0
    for sample in sorted(rollouts.glob("s*")):
        for run in sorted(sample.glob("run_*")):
            results_path = run / "task_results.jsonl"
            calls_path = run / "llm_calls.jsonl.gz"
            if not results_path.exists() or not calls_path.exists():
                continue
            results = {}
            for line in results_path.read_text().splitlines():
                row = json.loads(line)
                results[row["instance_id"]] = row
            # After compaction the first user message is a summary instead of the issue; the
            # summary is the reply of an earlier call of the same task, logged before it.
            summaries: dict[str, str] = {}
            with gzip.open(calls_path, "rt") as stream:
                for line in stream:
                    call = json.loads(line)
                    issue = call["issue_head"]
                    found = [i for i, head in heads.items() if i in results and head in issue]
                    if not found:
                        found = list({i for text, i in summaries.items() if text in issue})
                    if len(found) != 1:
                        unmatched += 1
                        continue
                    reply = ((call.get("message") or {}).get("content") or "").strip()
                    if len(reply) >= 100:
                        summaries[reply[:200]] = found[0]
                    key = (sample.name, found[0])
                    record = trajectories.setdefault(
                        key, {"task": found[0], "resolved": results[found[0]]["resolved"],
                              "calls": []},
                    )  # fmt: skip
                    record["calls"].append(call)
    print(f"rollouts: {len(trajectories)} trajectories, {unmatched} calls not matched to a task",
          flush=True)  # fmt: skip
    return list(trajectories.values())


def reads_git_history(trajectory: dict) -> bool:
    return any(GIT_HISTORY_RE.search(json.dumps(call["message"])) for call in trajectory["calls"])


def load_steps(model_dir: Path, rollouts: Path, tasks_path: Path, max_context: int):
    """Steps (prompt ids, sampled ids) from at most MAX_PER_TASK resolved rollouts per task."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    trajectories = read_rollouts(rollouts, tasks_path)
    resolved = [t for t in trajectories if t["resolved"]]
    clean = [t for t in resolved if not reads_git_history(t)]
    without_ids = sum(1 for t in clean for c in t["calls"] if not c["prompt_token_ids"])
    if without_ids:
        raise SystemExit(f"{without_ids} calls have no token ids (vLLM without return_token_ids).")
    by_task: dict[str, list[dict]] = {}
    for trajectory in sorted(clean, key=lambda t: len(t["calls"])):
        by_task.setdefault(trajectory["task"], []).append(trajectory)
    kept = [t for group in by_task.values() for t in group[:MAX_PER_TASK]]
    print(f"resolved {len(resolved)} of {len(trajectories)}; {len(resolved) - len(clean)} read git "
          f"history; kept {len(kept)} from {len(by_task)} tasks", flush=True)  # fmt: skip

    steps, too_long = [], 0
    for trajectory in kept:
        for call in trajectory["calls"]:
            target = call["token_ids"]
            if not target or len(target) > max_context // 2:
                too_long += 1
                continue
            prompt = call["prompt_token_ids"]
            budget = max_context - len(target)
            if len(prompt) > budget:
                text = tokenizer.decode(prompt, skip_special_tokens=False)
                prompt = fit_prompt(text, tokenizer, budget)
            if prompt is None:
                too_long += 1
                continue
            steps.append({"prompt": prompt, "target": target, "repo": trajectory["task"],
                          "tier": "rollout", "edit": True})  # fmt: skip
    print(f"steps: {len(steps)}, {too_long} left out as too long", flush=True)
    return steps


def split_by_task(steps, max_train: int):
    tasks = sorted({s["repo"] for s in steps})
    random.Random(SEED).shuffle(tasks)
    held_out = set(tasks[: max(1, int(len(tasks) * VAL_TASK_FRACTION))])
    train = [s for s in steps if s["repo"] not in held_out]
    val = [s for s in steps if s["repo"] in held_out]
    random.Random(SEED).shuffle(train)
    # The shortest steps keep validation within memory on a 22 GiB GPU, where an OOM would be fatal.
    val.sort(key=lambda s: len(s["prompt"]) + len(s["target"]))
    return train[:max_train], val[:MAX_VAL_STEPS]


def wrap_modules(model) -> dict[str, LoraLinear]:
    wrapped: dict[str, LoraLinear] = {}
    for name, module in list(model.named_modules()):
        match = LAYER_RE.search(name)
        if not match or "vision" in name or "audio" in name or not isinstance(module, nn.Linear):
            continue
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        lora = LoraLinear(module)
        setattr(parent, match.group(2), lora)
        wrapped[f"layers.{match.group(1)}.self_attn.{match.group(2)}"] = lora
    if not wrapped:
        raise RuntimeError("no target modules found")
    return wrapped


def check_against_sample(wrapped: dict[str, LoraLinear], data_dir: Path) -> None:
    """The official sample adapter fixes tensor names and feature sizes that vLLM expects."""
    path = next(data_dir.rglob("adapter_model.safetensors"))
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    for key, info in header.items():
        if key == "__metadata__":
            continue
        layer, kind = key.removeprefix(KEY_PREFIX).rsplit(".", 2)[:2]
        axis = 0 if kind == "lora_B" else 1
        actual = getattr(wrapped[layer], kind).shape[axis]
        if actual != info["shape"][axis]:
            raise RuntimeError(f"{key}: sample {info['shape']}, model has size {actual}")


def save_adapter(wrapped: dict[str, LoraLinear], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for layer, lora in wrapped.items():
        for kind in ("lora_A", "lora_B"):
            value = getattr(lora, kind).detach().to("cpu", torch.bfloat16).clone()
            tensors[f"{KEY_PREFIX}{layer}.{kind}.weight"] = value
    save_file(tensors, directory / "adapter_model.safetensors")
    config = {
        "base_model_name_or_path": f"google/{SERVED_MODEL}",
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "lora_alpha": ALPHA,
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": R,
        "target_modules": list(TARGET_MODULES),
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": False,
    }
    (directory / "adapter_config.json").write_text(json.dumps(config, indent=2))


def peak_gib() -> float:
    """The highest peak of any GPU."""
    count = torch.cuda.device_count()
    return max((torch.cuda.max_memory_allocated(i) / 2**30 for i in range(count)), default=0.0)


def reset_peaks() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)


def free_cache() -> None:
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i):
            torch.cuda.empty_cache()


def step_loss(model, step):
    device = model.get_input_embeddings().weight.device
    input_ids = torch.tensor([step["prompt"] + step["target"]], device=device)
    n = len(step["target"])
    logits = model(input_ids=input_ids, logits_to_keep=n + 1).logits[0, :-1]
    labels = torch.tensor(step["target"], device=logits.device)
    return F.cross_entropy(logits.float(), labels), n


@torch.no_grad()
def evaluate(model, subset) -> float:
    total, count = 0.0, 0
    for step in subset:
        loss, n = step_loss(model, step)
        total += loss.item() * n
        count += n
    return total / max(count, 1)


def smoke(model, train, params, optimizer) -> None:
    by_length = sorted(train, key=lambda s: len(s["prompt"]) + len(s["target"]))
    for goal in SMOKE_LENGTHS:
        step = min(by_length, key=lambda s: abs(len(s["prompt"]) + len(s["target"]) - goal))
        size = len(step["prompt"]) + len(step["target"])
        reset_peaks()
        begin = time.time()
        loss, _ = step_loss(model, step)
        loss.backward()
        print(
            f"smoke length={size} loss={loss.item():.4f} "
            f"seconds={time.time() - begin:.1f} peak_gib={peak_gib():.1f}",
            flush=True,
        )
        optimizer.zero_grad(set_to_none=True)
    print("smoke finished; no adapter was trained", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, help="Skips setup when given with --data-dir.")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--rollouts-dir", type=Path, help=f"<output>/{ROLLOUTS} by default")
    parser.add_argument("--tasks", type=Path, help="tasks.jsonl; the competition's by default")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-context", type=int, default=8192)
    parser.add_argument("--max-train-steps", type=int, default=600, help="one epoch at most")
    parser.add_argument("--time-limit-hours", type=float, default=10.0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.output_dir is None or args.model_dir is None:
        from kaggle_ws import get_paths, is_kaggle

        paths = get_paths(COMPETITION)
        args.output_dir = args.output_dir or paths.output / EXP
        if is_kaggle():
            resume_from_inputs(args.output_dir)
        if args.model_dir is None and is_kaggle():
            args.model_dir, args.data_dir = prepare_kaggle()
        elif args.model_dir is None:
            args.model_dir, args.data_dir = prepare_colab(paths.data)
        if args.rollouts_dir is None:
            from kaggle_ws import find_kaggle_inputs

            found = find_kaggle_inputs(ROLLOUTS) if is_kaggle() else []
            args.rollouts_dir = found[0] if found else paths.output / ROLLOUTS
        if args.tasks is None:
            args.tasks = paths.data / "tasks.jsonl"

    random.seed(SEED)
    torch.manual_seed(SEED)
    started = time.time()
    deadline = started + args.time_limit_hours * 3600
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "checkpoint.pt"

    context = 8192 if args.smoke else args.max_context
    steps = load_steps(args.model_dir, args.rollouts_dir, args.tasks, context)
    train, val = split_by_task(steps, args.max_train_steps)
    longest_val = max((len(s["prompt"]) + len(s["target"]) for s in val), default=0)
    print(f"steps: {len(steps)} train={len(train)} val={len(val)}", flush=True)
    for name, subset in (("train", train), ("val", val)):
        print(f"{name}: {len(subset)} steps from {len({s['repo'] for s in subset})} tasks", flush=True)
    print(f"longest validation step: {longest_val} tokens", flush=True)

    model = load_model(args.model_dir)
    model.requires_grad_(False)
    model.config.use_cache = False
    model.train()
    print(f"{type(model).__name__} loaded at {time.time() - started:.0f}s", flush=True)
    print(f"peak after load: {peak_gib():.1f} GiB", flush=True)

    wrapped = wrap_modules(model)
    check_against_sample(wrapped, args.data_dir)
    print(f"wrapped {len(wrapped)} modules", flush=True)
    params = [p for lora in wrapped.values() for p in (lora.lora_A, lora.lora_B)]
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=0.0)

    if args.smoke:
        smoke(model, train, params, optimizer)
        return

    total_updates = max(1, len(train) // GRAD_ACCUM)

    def lr_at(update: int) -> float:
        if update < WARMUP_STEPS:
            return (update + 1) / WARMUP_STEPS
        progress = (update - WARMUP_STEPS) / max(1, total_updates - WARMUP_STEPS)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    update, skipped, history, best = 0, 0, [], None
    state = None
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if state["skipped"] >= state["update"] * GRAD_ACCUM:
            print("ignoring a checkpoint in which every step was skipped", flush=True)
            state = None
    if state is not None:
        if state["max_context"] != args.max_context:
            raise ValueError(f"checkpoint used max_context={state['max_context']}")
        for param, saved in zip(params, state["params"], strict=True):
            param.data.copy_(saved.to(param.device))
        optimizer.load_state_dict(state["optimizer"])
        update, skipped = state["update"], state["skipped"]
        history, best = state["history"], state["best"]
        print(f"resumed at update {update}/{total_updates}", flush=True)

    def write_checkpoint() -> None:
        state = {
            "max_context": args.max_context,
            "params": [p.detach().cpu() for p in params],
            "optimizer": optimizer.state_dict(),
            "update": update,
            "skipped": skipped,
            "history": history,
            "best": best,
        }
        temporary = checkpoint_path.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(checkpoint_path)

    def write_metrics() -> None:
        metrics = {
            "max_context": args.max_context,
            "train_steps": len(train),
            "val_steps": len(val),
            "total_updates": total_updates,
            "updates": update,
            "skipped_steps": skipped,
            "best_val_nll": best,
            "history": history,
            "config": {
                "r": R,
                "alpha": ALPHA,
                "lr": LEARNING_RATE,
                "max_per_task": MAX_PER_TASK,
            },
        }
        (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    if best is None:
        best = evaluate(model, val)
        history.append({"update": 0, "val_nll": best})
        print(f"baseline val_nll={best:.4f} ({time.time() - started:.0f}s)", flush=True)

    while update < total_updates and time.time() < deadline:
        batch = train[update * GRAD_ACCUM : (update + 1) * GRAD_ACCUM]
        begin = time.time()
        running, seen = 0.0, 0
        for step in batch:
            try:
                loss, _ = step_loss(model, step)
                (loss / len(batch)).backward()
                running += loss.item()
                seen += 1
            except torch.cuda.OutOfMemoryError:
                skipped += 1
                free_cache()
                print(f"skipped a step after OOM (total {skipped})", flush=True)
        if seen == 0:
            raise SystemExit(f"Every step of update {update + 1} ran out of memory: GPU too small.")
        for group in optimizer.param_groups:
            group["lr"] = LEARNING_RATE * lr_at(update)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        update += 1
        print(
            f"update {update}/{total_updates} loss={running / max(seen, 1):.4f} grad={norm:.3f} "
            f"s/update={time.time() - begin:.0f} peak_gib={peak_gib():.1f} "
            f"elapsed={time.time() - started:.0f}s",
            flush=True,
        )
        if update % EVAL_EVERY == 0 or update == total_updates:
            nll = evaluate(model, val)
            history.append({"update": update, "val_nll": nll})
            print(f"val_nll={nll:.4f} (best {best:.4f})", flush=True)
            if nll < best:
                best = nll
                save_adapter(wrapped, args.output_dir / "main_lora")
        if update % CHECKPOINT_EVERY == 0 or update == total_updates:
            write_checkpoint()
            write_metrics()

    write_checkpoint()
    write_metrics()
    save_adapter(wrapped, args.output_dir / "main_lora_last")
    state = (
        "finished" if update == total_updates else "stopped at the time limit; run again to resume"
    )
    print(f"{state}: update {update}/{total_updates}, best val_nll={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
