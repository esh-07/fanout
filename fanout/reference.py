"""Slow, obviously-correct generation: full forward over the whole sequence for
every token, no cache, one sequence at a time. Used only by tests."""

from __future__ import annotations

import torch

from fanout.model import EOS, GPT
from fanout.sampler import sample
from fanout.sequence import Request


@torch.no_grad()
def reference_generate(model: GPT, req: Request) -> tuple[list[list[int]], list[list[torch.Tensor]]]:
    outs, logs = [], []
    p = req.params
    for i in range(req.n):
        gen = torch.Generator().manual_seed(req.seeds[i])
        tokens = list(req.prompt)
        log = []
        while True:
            logits = model(torch.tensor([tokens]))[0, -1]
            log.append(logits.clone())
            tok = sample(logits[None], [p.temperature], [p.top_p], [gen])[0]
            tokens.append(tok)
            n_gen = len(tokens) - len(req.prompt)
            if n_gen >= req.stop_length(i) or (tok == EOS and not p.ignore_eos):
                break
        outs.append(tokens[len(req.prompt) :])
        logs.append(log)
    return outs, logs
