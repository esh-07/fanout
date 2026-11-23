"""Runs one engine step: a flat batch of decode tokens and prefill chunks.

All tokens go through the dense layers together. Attention is split: decode
tokens (one query each) are grouped by context length and done as a few
batched SDPA calls, prefill chunks are done one sequence at a time.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from fanout.kv_cache import PagedKVCache, decode_attention, prefill_attention
from fanout.model import GPT
from fanout.scheduler import Scheduled
from fanout.sequence import Sequence


@dataclass
class _DecodeBucket:
    lo: int
    hi: int
    tables: torch.Tensor
    ctx: torch.Tensor


@dataclass
class _PrefillSeg:
    lo: int
    hi: int
    start: int
    blocks: torch.Tensor


def length_buckets(nblocks: list[int], slack: float) -> list[tuple[int, int]]:
    """Split an ascending list into runs whose padded size stays within `slack`
    of the real size. Padding a decode batch to its longest context wastes a lot
    of gather bandwidth when lengths are long-tailed."""
    out, lo, total = [], 0, 0
    for i, nb in enumerate(nblocks):
        if i > lo and nb * (i - lo + 1) > slack * (total + nb):
            out.append((lo, i))
            lo, total = i, 0
        total += nb
    if nblocks:
        out.append((lo, len(nblocks)))
    return out


class PagedRunner:
    def __init__(self, model: GPT, cache: PagedKVCache, bucket_slack: float | None = 1.3):
        self.model = model
        self.cache = cache
        self.bucket_slack = bucket_slack
        self.gathered_blocks = 0  # per layer; a deterministic proxy for gather bandwidth

    @torch.no_grad()
    def execute(self, scheduled: list[Scheduled]) -> tuple[torch.Tensor, list[Sequence]]:
        """Returns logits for every sequence that reached the end of its known
        tokens this step, and those sequences in row order."""
        bs = self.cache.block_size
        decode = sorted((s.seq for s in scheduled if s.num_tokens == 1), key=lambda q: q.num_computed)
        prefill = [s for s in scheduled if s.num_tokens > 1]

        tok: list[int] = []
        pos: list[int] = []
        slot: list[int] = []
        for seq in decode:
            p = seq.num_computed
            tok.append(seq.tokens[p])
            pos.append(p)
            slot.append(seq.block_table[p // bs] * bs + p % bs)

        nblocks = [p // bs + 1 for p in pos]
        buckets = []
        spans = length_buckets(nblocks, self.bucket_slack) if self.bucket_slack else [(0, len(decode))]
        for lo, hi in spans:
            if lo == hi:
                continue
            width = max(nblocks[lo:hi])
            tables = torch.tensor(
                [decode[j].block_table[: nblocks[j]] + [0] * (width - nblocks[j]) for j in range(lo, hi)]
            )
            buckets.append(_DecodeBucket(lo, hi, tables, torch.tensor(pos[lo:hi]) + 1))
            self.gathered_blocks += tables.numel()

        segs = []
        # A one-token chunk is not always a decode: a prefill can be cut down to
        # one token by the budget, and then there is nothing to sample yet.
        logit_rows = [j for j, seq in enumerate(decode) if seq.num_computed + 1 == seq.num_tokens]
        sampled = [decode[j] for j in logit_rows]
        for s in prefill:
            seq, n, p0 = s.seq, s.num_tokens, s.seq.num_computed
            lo = len(tok)
            tok.extend(seq.tokens[p0 : p0 + n])
            pos.extend(range(p0, p0 + n))
            bt = seq.block_table
            slot.extend(bt[p // bs] * bs + p % bs for p in range(p0, p0 + n))
            segs.append(_PrefillSeg(lo, lo + n, p0, torch.tensor(bt[: -(-(p0 + n) // bs)])))
            if p0:
                self.gathered_blocks += segs[-1].blocks.numel()
            if p0 + n == seq.num_tokens:
                logit_rows.append(lo + n - 1)
                sampled.append(seq)

        m = self.model
        H, Dh = m.cfg.n_head, m.cfg.head_dim
        T = len(tok)
        tok_t, pos_t, slot_t = torch.tensor(tok), torch.tensor(pos), torch.tensor(slot)
        x = m.wte(tok_t)
        for li, blk in enumerate(m.blocks):
            q, k, v = blk.qkv(blk.ln1(x)).view(T, 3, H, Dh).unbind(1)
            q, k = m.rotary(q, pos_t), m.rotary(k, pos_t)
            v = v.contiguous()
            self.cache.write(li, slot_t, k, v)
            att = torch.empty_like(q)
            for b in buckets:
                att[b.lo : b.hi] = decode_attention(q[b.lo : b.hi], self.cache, li, b.tables, b.ctx)
            for g in segs:
                att[g.lo : g.hi] = prefill_attention(
                    q[g.lo : g.hi], k[g.lo : g.hi], v[g.lo : g.hi], g.start, self.cache, li, g.blocks
                )
            x = x + blk.proj(att.view(T, -1))
            x = x + blk.mlp(blk.ln2(x))
        logits = m.lm_head(x[torch.tensor(logit_rows, dtype=torch.long)])
        return logits, sampled
