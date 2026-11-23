"""Where a CPU step goes: run the paged engine on the main workload under
cProfile and report the share of time in the few ops that matter."""

from __future__ import annotations

import cProfile
import json
import pstats
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fanout.engine import Engine  # noqa: E402
from fanout.model import load_model  # noqa: E402
from fanout.workload import grpo_workload  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import BASE, CKPT, RESULTS  # noqa: E402

OPS = {
    "KV gather (index_select)": "index_select",
    "attention (SDPA)": "scaled_dot_product_attention",
    "dense layers (linear)": "linear",
    "KV write (index_copy_)": "index_copy_",
}


def matmul_scaling() -> dict[int, float]:
    """GFLOP/s of one d_model -> 4*d_model projection at a few batch sizes. On a
    single core this saturates early, which is why extra concurrency buys the
    CPU engine much less than it buys a weight-bandwidth-bound GPU."""
    w = torch.randn(256, 1024)
    out = {}
    for m in (1, 4, 16, 64, 256):
        a = torch.randn(m, 256)
        for _ in range(5):
            a @ w
        n, t = 200, time.perf_counter()
        for _ in range(n):
            a @ w
        out[m] = 2 * m * 256 * 1024 * n / (time.perf_counter() - t) / 1e9
    return out


def main() -> None:
    torch.set_num_threads(1)
    model = load_model(str(CKPT) if CKPT.exists() else None)
    eng = Engine(model, BASE)
    for r in grpo_workload(32, 8, seed=0):
        eng.add_request(r)
    for _ in range(50):  # get past the initial prefill burst
        eng.step()
    prof = cProfile.Profile()
    prof.enable()
    for _ in range(200):
        eng.step()
    prof.disable()
    stats = pstats.Stats(prof)
    total = stats.total_tt
    share = {}
    for label, name in OPS.items():
        share[label] = sum(v[2] for k, v in stats.stats.items() if k[2].endswith(name) or name in k[2]) / total
    share["everything else (Python, sampling, norms, ...)"] = 1 - sum(share.values())
    gflops = matmul_scaling()
    out = {"steps": 200, "seconds": total, "running_at_end": len(eng.scheduler.running), "share": share,
           "matmul_gflops_by_batch": gflops}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "profile.json").write_text(json.dumps(out, indent=1))
    for k, v in share.items():
        print(f"{v:6.1%}  {k}")
    print("matmul GFLOP/s by batch:", {m: round(g) for m, g in gflops.items()})


if __name__ == "__main__":
    main()
