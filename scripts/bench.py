"""Benchmarks behind every number in the README.

    python scripts/bench.py all            # ~10-15 min on one core
    python scripts/bench.py main --quick   # smoke run

Each experiment writes results/<name>.json. Throughput is wall-clock on one
CPU thread; every other metric is a deterministic count.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fanout.costmodel import H100, LLAMA_8B, run_seconds  # noqa: E402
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
MODES = ["static", "contiguous", "paged", "paged+apc", "paged+fork"]


def make_engine(model, mode: str, pool_tokens: int):
    if mode == "static":
        # Same memory as the others: each row holds longest prompt + max_tokens.
        return StaticBatchEngine(model, max_rows=pool_tokens // (MAX_PROMPT + MAX_TOKENS), max_model_len=MAX_PROMPT + MAX_TOKENS)
    cfg = replace(BASE, num_blocks=pool_tokens // BLOCK)
    cfg = {
        "contiguous": replace(cfg, reserve_full=True),
        "paged": cfg,
        "paged+apc": replace(cfg, prefix_cache=True),
        "paged+fork": replace(cfg, fork=True),
        "paged+fork+apc": replace(cfg, fork=True, prefix_cache=True),
    }[mode]
    return Engine(model, cfg)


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
    est = run_seconds(st.work)
    d["est_gpu_seconds"] = est
    d["est_gpu_tok_per_s"] = gen / est
    return d


def run(model, mode: str, requests, pool_tokens: int, online: bool = False, keep_trace: bool = False):
    engine = make_engine(model, mode, pool_tokens)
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
    for mode in MODES + ["paged+fork+apc"]:
        r, toks[mode] = run(model, mode, reqs, 32768, keep_trace=True)
        log("main", mode, r)
        out[mode] = r
    for mode in out:
        out[mode]["outputs_identical_to_paged"] = agreement(toks[mode], toks["paged"])
    return {"workload": {"prompts": n, "group": 8, "pool_tokens": 32768}, "runs": out}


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
    n = 8 if quick else 32
    reqs = grpo_workload(n, 8, seed=2)
    out = {}
    for pool in (8192, 16384, 32768, 65536, 131072):
        out[pool] = {}
        for mode in ("contiguous", "paged", "paged+fork"):
            r, _ = run(model, mode, reqs, pool)
            log(f"pool={pool}", mode, r)
            out[pool][mode] = r
    return {"workload": {"prompts": n, "group": 8}, "runs": out}


def exp_dispersion(model, quick: bool) -> dict:
    n = 6 if quick else 24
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
    n = 12 if quick else 48
    # Calibrate the arrival rate to this machine: capacity of the best engine on
    # the same workload, offline.
    base = grpo_workload(n, 8, seed=4)
    cap, _ = run(model, "paged+fork", base, 32768)
    capacity = cap["groups_per_s"]
    out = {"capacity_groups_per_s": capacity}
    for load in (0.5, 0.9):
        out[load] = {}
        for mode in ("static", "contiguous", "paged", "paged+fork"):
            reqs = with_poisson_arrivals(grpo_workload(n, 8, seed=4), rate=load * capacity, seed=4)
            r, _ = run(model, mode, reqs, 32768, online=True)
            log(f"load={load}", mode, r)
            out[load][mode] = r
    return {"workload": {"prompts": n, "group": 8, "pool_tokens": 32768}, "runs": out}


EXPERIMENTS = {
    "main": exp_main,
    "group_sweep": exp_group_sweep,
    "memory_sweep": exp_memory_sweep,
    "dispersion": exp_dispersion,
    "poisson": exp_poisson,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=list(EXPERIMENTS) + ["all"])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    model = load_model(str(CKPT) if CKPT.exists() else None)
    names = list(EXPERIMENTS) if args.which == "all" else [args.which]
    for name in names:
        t = time.perf_counter()
        payload = EXPERIMENTS[name](model, args.quick)
        payload["env"] = env_info(model)
        payload["seconds"] = time.perf_counter() - t
        save(name + ("_quick" if args.quick else ""), payload)


if __name__ == "__main__":
    main()
