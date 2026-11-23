"""Benchmarks behind every number in the README.

    python scripts/bench.py all --jobs 4   # ~25 min on 4 cores (what bench.sh runs)
    python scripts/bench.py all            # ~30 min, everything on one core
    python scripts/bench.py main --quick   # smoke run

Each experiment writes results/<name>.json (results/<name>_quick.json with
--quick, which is gitignored). Measured throughput is wall-clock
on one CPU thread; every other metric is a deterministic count or comes from
the cost model.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fanout.costmodel import H100, LLAMA_8B, alone_seconds, run_seconds  # noqa: E402
from fanout.engine import Engine, EngineConfig  # noqa: E402
from fanout.model import load_model  # noqa: E402
from fanout.static import StaticBatchEngine  # noqa: E402
from fanout.workload import grpo_workload, with_poisson_arrivals  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
CKPT = Path(__file__).resolve().parents[1] / "checkpoints" / "char-gpt.pt"

BLOCK = 16
MAX_PROMPT, MAX_TOKENS = 256, 512
BASE = EngineConfig(
    num_blocks=2048, block_size=BLOCK, max_num_seqs=256, max_batched_tokens=1024, max_model_len=MAX_PROMPT + MAX_TOKENS
)
MODES = ["static", "contiguous", "paged", "paged+apc", "paged+apc-eager", "paged+fork"]


def make_engine(model, mode: str, pool_tokens: int, clock: str = "wall"):
    if mode == "static":
        # Same memory as the others: each row holds longest prompt + max_tokens.
        rows = pool_tokens // (MAX_PROMPT + MAX_TOKENS)
        return StaticBatchEngine(model, max_rows=rows, max_model_len=MAX_PROMPT + MAX_TOKENS, clock=clock)
    cfg = replace(BASE, num_blocks=pool_tokens // BLOCK)
    cfg = {
        "contiguous": replace(cfg, reserve_full=True),
        "paged": cfg,
        "paged+apc": replace(cfg, prefix_cache=True),
        "paged+apc-eager": replace(cfg, prefix_cache=True, cache_on_allocate=True),
        "paged+fork": replace(cfg, fork=True),
        "paged+fork+apc": replace(cfg, fork=True, prefix_cache=True, cache_on_allocate=True),
    }[mode]
    return Engine(model, cfg, clock=clock)


def summarize(engine, completions, requests) -> dict:
    st = engine.stats
    d = st.as_dict()
    gen = st.generated_tokens
    d["computed_per_generated"] = st.tokens_computed / gen
    decode_conc = [n for _, n, _ in st.trace if n > 0]
    d["mean_running"] = statistics.fmean(decode_conc) if decode_conc else 0.0
    by_req: dict[int, list] = {}
    for c in completions:
        by_req.setdefault(c.request_id, []).append(c)
    group_lat = [max(c.finish for c in cs) - cs[0].arrival for cs in by_req.values()]
    ttft = [min(c.first_token for c in cs) - cs[0].arrival for cs in by_req.values()]
    d["group_latency_p50"] = float(np.percentile(group_lat, 50))
    d["group_latency_p90"] = float(np.percentile(group_lat, 90))
    d["ttft_p50"] = float(np.percentile(ttft, 50))
    d["ttft_p90"] = float(np.percentile(ttft, 90))
    d["groups_per_s"] = len(requests) / st.wall_seconds
    d["clock_seconds"] = engine.clock.now()
    est = run_seconds(st.work)
    d["est_gpu_seconds"] = est
    d["est_gpu_tok_per_s"] = gen / est
    return d


def run(model, mode: str, requests, pool_tokens: int, online: bool = False, keep_trace: bool = False, clock: str = "wall"):
    engine = make_engine(model, mode, pool_tokens, clock)
    reqs = [replace(r) for r in requests]  # engines must not share mutable request state
    comps = engine.run_online(reqs) if online else engine.run_offline(reqs)
    out = summarize(engine, comps, reqs)
    if keep_trace:
        out["trace"] = engine.stats.trace
        out["work"] = engine.stats.work
    tokens = {f"{c.request_id}.{c.index}": c.tokens for c in comps}
    return out, tokens


def agreement(a: dict, b: dict) -> float:
    return sum(a[k] == b[k] for k in a) / len(a)


def env_info(model) -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cpu": platform.processor() or platform.machine(),
        "threads": torch.get_num_threads(),
        "checkpoint": CKPT.name if CKPT.exists() else None,
        "params": sum(p.numel() for p in model.parameters()),
        "cost_model": {"model": LLAMA_8B.name, "hardware": H100.name, "kv_bytes_per_token": LLAMA_8B.kv_bytes_per_token},
    }


def save(name: str, payload: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(payload, indent=1))
    print(f"wrote results/{name}.json", flush=True)


def log(name: str, mode: str, r: dict) -> None:
    print(
        f"[{name}] {mode:15s} {r['generated_tok_per_s']:8.0f} tok/s  steps={r['steps']:5d}  "
        f"prompt={r['prompt_tokens_computed']:6d}  peakKV={r['peak_kv_tokens']:6d}  "
        f"running={r['mean_running']:6.1f}  preempt={r['preemptions']}  wall={r['wall_seconds']:.1f}s  "
        f"est_gpu={r['est_gpu_tok_per_s']:7.0f} tok/s",
        flush=True,
    )


# ---------------------------------------------------------------- experiments


def exp_main(model, quick: bool) -> dict:
    n = 8 if quick else 32
    reqs = grpo_workload(n, 8, seed=0)
    out, toks = {}, {}
    for mode in MODES:
        r, toks[mode] = run(model, mode, reqs, 32768, keep_trace=True)
        log("main", mode, r)
        out[mode] = r
    for mode in out:
        out[mode]["outputs_identical_to_paged"] = agreement(toks[mode], toks["paged"])
    longest = max(x for r in reqs for x in r.stop_lengths)
    return {"workload": {"prompts": n, "group": 8, "pool_tokens": 32768, "longest_completion": longest}, "runs": out}


def exp_group_sweep(model, quick: bool) -> dict:
    total = 64 if quick else 256
    out = {}
    for g in (1, 2, 4, 8, 16):
        reqs = grpo_workload(total // g, g, seed=1)
        out[g] = {}
        for mode in ("paged", "paged+fork"):
            r, _ = run(model, mode, reqs, 32768)
            log(f"G={g}", mode, r)
            out[g][mode] = r
    return {"workload": {"completions": total, "pool_tokens": 32768}, "runs": out}


def exp_memory_sweep(model, quick: bool) -> dict:
    """KV pool from 8k token slots up to 400k, about what an 80 GB H100 has left
    for KV next to an 8B model's weights (400k x 128 KiB = 50 GiB)."""
    n = 8 if quick else 32
    reqs = grpo_workload(n, 8, seed=2)
    out = {}
    for pool in (8192, 16384, 32768, 65536, 409600):
        out[pool] = {}
        for mode in ("static", "contiguous", "paged", "paged+fork", "paged+fork+apc"):
            r, _ = run(model, mode, reqs, pool)
            log(f"pool={pool}", mode, r)
            out[pool][mode] = r
    return {"workload": {"prompts": n, "group": 8}, "runs": out}


def exp_dispersion(model, quick: bool) -> dict:
    n = 6 if quick else 16
    out = {}
    for sigma in (0.0, 0.4, 0.8, 1.2):
        reqs = grpo_workload(n, 8, seed=3, sigma=sigma)
        out[sigma] = {}
        for mode in ("static", "contiguous", "paged"):
            r, _ = run(model, mode, reqs, 32768)
            log(f"sigma={sigma}", mode, r)
            out[sigma][mode] = r
    return {"workload": {"prompts": n, "group": 8, "pool_tokens": 32768}, "runs": out}


def exp_poisson(model, quick: bool) -> dict:
    """Groups arrive as a Poisson process. Time is the cost model's virtual
    clock, so latencies are what the 8B/H100 model predicts for exactly the
    steps each engine chose to run, and do not depend on this machine."""
    n = 8 if quick else 32
    base = grpo_workload(n, 8, seed=4)
    cap, _ = run(model, "paged+fork", base, 32768, clock="model")
    capacity = n / cap["est_gpu_seconds"]  # groups per modeled second, offline
    # Lower bound for "group done": the group's longest completion with the GPU to itself.
    alone = [alone_seconds(len(r.prompt), max(r.stop_lengths)) for r in base]
    out = {"capacity_groups_per_s": capacity, "straggler_alone_p50": float(np.percentile(alone, 50)),
           "straggler_alone_p90": float(np.percentile(alone, 90))}
    for load in (0.5, 0.9):
        out[load] = {}
        for mode in ("static", "contiguous", "paged", "paged+fork"):
            reqs = with_poisson_arrivals(grpo_workload(n, 8, seed=4), rate=load * capacity, seed=4)
            r, _ = run(model, mode, reqs, 32768, online=True, clock="model")
            log(f"load={load}", mode, r)
            out[load][mode] = r
    return {"workload": {"prompts": n, "group": 8, "pool_tokens": 32768}, "runs": out}


def exp_gather(model, quick: bool) -> dict:
    """Decode attention with and without length buckets."""
    reqs = grpo_workload(8 if quick else 32, 8, seed=0)
    out = {}
    for slack in (None, 1.3, 1.1):
        engine = Engine(model, replace(BASE, bucket_slack=slack))
        comps = engine.run_offline([replace(r) for r in reqs])
        r = summarize(engine, comps, reqs)
        print(f"[gather] slack={slack}: {r['gathered_blocks']} blocks gathered, {r['generated_tok_per_s']:.0f} tok/s", flush=True)
        out[str(slack)] = r
    return {"workload": {"prompts": len(reqs), "group": 8, "pool_tokens": 32768}, "runs": out}


EXPERIMENTS = {
    "main": exp_main,
    "gather": exp_gather,
    "group_sweep": exp_group_sweep,
    "memory_sweep": exp_memory_sweep,
    "dispersion": exp_dispersion,
    "poisson": exp_poisson,
}


# Experiments whose CPU timings are reported as such run alone; the sweeps are
# reported almost entirely in deterministic counts and modeled time, so with
# --jobs they run as parallel single-threaded processes afterwards.
TIMED = ("main", "gather")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=list(EXPERIMENTS) + ["all"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=1, help="parallel processes for the untimed sweeps")
    args = ap.parse_args()
    torch.set_num_threads(1)
    model = load_model(str(CKPT) if CKPT.exists() else None)
    names = list(EXPERIMENTS) if args.which == "all" else [args.which]
    if args.which == "all" and args.jobs > 1:
        rest = [n for n in names if n not in TIMED]
        names = [n for n in names if n in TIMED]
    else:
        rest = []
    for name in names:
        t = time.perf_counter()
        payload = EXPERIMENTS[name](model, args.quick)
        payload["env"] = env_info(model)
        payload["seconds"] = time.perf_counter() - t
        save(name + ("_quick" if args.quick else ""), payload)
    if rest:
        procs = []
        for name in rest:
            cmd = [sys.executable, __file__, name] + (["--quick"] if args.quick else [])
            procs.append(subprocess.Popen(cmd))
            while sum(p.poll() is None for p in procs) >= args.jobs:
                time.sleep(1)
        if any(p.wait() for p in procs):
            sys.exit("a sweep failed")


if __name__ == "__main__":
    main()
