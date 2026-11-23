"""Synthetic rollout workloads.

Prompts are held-out stdlib source windows. Output lengths are drawn from a
clipped lognormal and enforced as forced stops (`ignore_eos` plus a per-
completion stop length), the same trick vLLM's own benchmarks use, so that cost
depends on the length distribution and not on the weights. The one exception is
prefix-cache hits after preemption: block hashes include sampled tokens.
"""

from __future__ import annotations

import numpy as np

from fanout.corpus import sample_prompts
from fanout.sequence import Request, SamplingParams


def grpo_workload(
    n_prompts: int,
    group: int,
    seed: int = 0,
    prompt_len: tuple[int, int] = (64, 256),
    median_out: float = 96.0,
    sigma: float = 0.9,
    max_tokens: int = 512,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> list[Request]:
    rng = np.random.default_rng(seed)
    lens = rng.integers(prompt_len[0], prompt_len[1] + 1, size=n_prompts).tolist()
    prompts = sample_prompts(lens, seed)
    stops = np.clip(np.rint(rng.lognormal(np.log(median_out), sigma, size=(n_prompts, group))), 4, max_tokens)
    params = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens, ignore_eos=True)
    return [
        Request(
            request_id=r,
            prompt=prompts[r],
            params=params,
            seeds=[seed * 1_000_003 + r * 1009 + i for i in range(group)],
            stop_lengths=stops[r].astype(int).tolist(),
        )
        for r in range(n_prompts)
    ]


def with_poisson_arrivals(requests: list[Request], rate: float, seed: int = 0) -> list[Request]:
    """Assign arrival times (seconds) from a Poisson process with `rate` requests/s."""
    rng = np.random.default_rng(seed + 17)
    t = np.cumsum(rng.exponential(1.0 / rate, size=len(requests)))
    for r, a in zip(requests, t):
        r.arrival = float(a)
    return requests
