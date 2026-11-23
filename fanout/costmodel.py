"""Replay an engine's per-step work through a roofline cost model.

CPU wall-clock in this repo is dominated by things a GPU engine does not pay
(see README), so every run also gets an estimate of what the same sequence of
steps would cost for a realistic model on a realistic accelerator. This is a
model, not a measurement: each step costs max(FLOPs / achievable FLOP/s,
bytes moved / achievable bandwidth). It ignores kernel launch and scheduler
overhead, communication, and attention-kernel inefficiency at short contexts.
"""

from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelShape:
    name: str
    params: float
    n_layer: int
    n_head: int
    n_kv_head: int
    head_dim: int
    bytes_per_value: int = 2  # bf16 weights and KV

    @property
    def kv_bytes_per_token(self) -> int:
        return 2 * self.n_layer * self.n_kv_head * self.head_dim * self.bytes_per_value


@dataclass(frozen=True)
class Hardware:
    name: str
    flops: float  # achievable, not peak
    bandwidth: float  # achievable bytes/s


LLAMA_8B = ModelShape("8B dense, GQA 32q/8kv heads", 8.0e9, 32, 32, 8, 128)
# H100 SXM: 989 TFLOP/s dense bf16 and 3.35 TB/s HBM3 peak; assume 60% / 80% achieved.
H100 = Hardware("H100 SXM (60% of peak FLOP/s, 80% of peak HBM)", 0.6 * 989e12, 0.8 * 3.35e12)


def step_seconds(work: tuple[int, int, int, int, int], m: ModelShape = LLAMA_8B, hw: Hardware = H100) -> float:
    n_decode, decode_ctx, n_prefill, prefill_pairs, prefill_keys = work
    tokens = n_decode + n_prefill
    attn_flops = 4 * m.n_layer * m.n_head * m.head_dim * (decode_ctx + prefill_pairs)
    flops = 2 * m.params * tokens + attn_flops
    moved = m.params * m.bytes_per_value + m.kv_bytes_per_token * (decode_ctx + prefill_keys + tokens)
    return max(flops / hw.flops, moved / hw.bandwidth)


def alone_seconds(prompt_len: int, n_tokens: int, m: ModelShape = LLAMA_8B, hw: Hardware = H100) -> float:
    """One sequence with the accelerator to itself: prefill, then n_tokens - 1
    decode steps (the first token comes from the prefill)."""
    P = prompt_len
    t = step_seconds((0, 0, P, P * (P + 1) // 2, P), m, hw)
    return t + sum(step_seconds((1, P + i + 1, 0, 0, 0), m, hw) for i in range(n_tokens - 1))


def run_seconds(work: list[tuple[int, int, int, int, int]], m: ModelShape = LLAMA_8B, hw: Hardware = H100) -> float:
    return sum(step_seconds(w, m, hw) for w in work)


class WallClock:
    def __init__(self) -> None:
        self._t0 = time.perf_counter()

    def now(self) -> float:
        return time.perf_counter() - self._t0

    def step(self, work: tuple[int, int, int, int, int]) -> None:
        pass

    def wait_until(self, t: float) -> None:
        time.sleep(max(0.0, t - self.now()))


class ModelClock:
    """Virtual time in which each engine step takes as long as the cost model
    says it would. The engine still executes every step for real; only the
    timestamps (arrivals, first tokens, finishes) live on this clock. Online
    experiments use it so latencies are deterministic and GPU-shaped instead of
    reflecting a busy CPU."""

    def __init__(self, m: ModelShape = LLAMA_8B, hw: Hardware = H100) -> None:
        self.t = 0.0
        self.m, self.hw = m, hw

    def now(self) -> float:
        return self.t

    def step(self, work: tuple[int, int, int, int, int]) -> None:
        self.t += step_seconds(work, self.m, self.hw)

    def wait_until(self, t: float) -> None:
        self.t = max(self.t, t)
