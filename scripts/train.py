"""Train the byte-level GPT on stdlib source for a fixed wall-clock budget.

The benchmarks do not depend on weight quality (output lengths are fixed per
sequence, see fanout/workload.py), so this exists to make samples readable and
to make sure the engines are exercised with non-degenerate logits.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fanout.corpus import load_split  # noqa: E402
from fanout.model import GPT, ModelConfig  # noqa: E402


def batches(data: np.ndarray, batch: int, seq: int, rng: np.random.Generator):
    while True:
        starts = rng.integers(0, len(data) - seq - 1, size=batch)
        x = np.stack([data[s : s + seq + 1] for s in starts]).astype(np.int64)
        t = torch.from_numpy(x)
        yield t[:, :-1], t[:, 1:]


@torch.no_grad()
def evaluate(model: GPT, data: np.ndarray, seq: int, n: int = 16) -> float:
    rng = np.random.default_rng(1234)
    x, y = next(batches(data, n, seq, rng))
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default=str(ROOT / "checkpoints" / "char-gpt.pt"))
    args = ap.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(0)
    train, heldout = load_split("train"), load_split("heldout")
    cfg = ModelConfig()
    model = GPT(cfg)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )
    budget = args.minutes * 60
    warmup = 50
    rng = np.random.default_rng(0)
    log = []
    t0 = time.perf_counter()
    for step, (x, y) in enumerate(batches(train, args.batch, args.seq, rng)):
        elapsed = time.perf_counter() - t0
        if elapsed > budget:
            break
        frac = min(elapsed / budget, 1.0)  # cosine schedule over wall-clock, not steps
        lr = args.lr * min(1.0, (step + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            model.eval()
            val = evaluate(model, heldout, args.seq)
            model.train()
            log.append({"step": step, "seconds": round(elapsed, 1), "train": loss.item(), "heldout": val})
            print(json.dumps(log[-1]), flush=True)

    model.eval()
    final = {"steps": step, "tokens": step * args.batch * args.seq, "heldout_loss": evaluate(model, heldout, args.seq, 64)}
    print(json.dumps(final))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.half() for k, v in model.state_dict().items()}
    torch.save({"config": cfg.__dict__, "model": state}, args.out)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "train_log.json").write_text(json.dumps({"log": log, "final": final}, indent=1))


if __name__ == "__main__":
    main()
