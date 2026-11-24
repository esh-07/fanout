"""Temperature / top-p sampling with one RNG stream per sequence.

Each sampled token consumes exactly one uniform from its sequence's own
generator, and all math is row-wise, so given its logits, a sequence's sampled
token does not depend on what else happens to share its batch, on preemption,
or on which engine runs it. With a float64 model the logits don't move enough
to matter either, which is what lets tests compare engines token for token.
"""

from __future__ import annotations

import torch


def sample(
    logits: torch.Tensor,
    temperatures: list[float],
    top_ps: list[float],
    generators: list[torch.Generator | None],
) -> list[int]:
    logits = logits.double()
    B, V = logits.shape
    out = [0] * B
    greedy = [i for i, t in enumerate(temperatures) if t == 0.0]
    stoch = [i for i, t in enumerate(temperatures) if t > 0.0]
    if greedy:
        for i, tok in zip(greedy, logits[greedy].argmax(-1).tolist()):
            out[i] = tok
    if stoch:
        temp = torch.tensor([temperatures[i] for i in stoch], dtype=torch.float64).unsqueeze(-1)
        top_p = torch.tensor([top_ps[i] for i in stoch], dtype=torch.float64).unsqueeze(-1)
        probs = torch.softmax(logits[stoch] / temp, dim=-1)
        sp, si = probs.sort(dim=-1, descending=True, stable=True)
        # drop a token once the mass ranked above it already covers top_p
        sp = sp.masked_fill(sp.cumsum(-1) - sp >= top_p, 0.0)
        cdf = sp.cumsum(-1)
        u = torch.stack([torch.rand((), generator=generators[i], dtype=torch.float64) for i in stoch])
        pick = torch.searchsorted(cdf, (u * cdf[:, -1]).unsqueeze(-1), right=True).clamp_max(V - 1)
        for i, tok in zip(stoch, si.gather(-1, pick).squeeze(-1).tolist()):
            out[i] = tok
    return out
