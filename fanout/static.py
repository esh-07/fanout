"""Naive static batching, the way a plain `generate()` loop does it.

A batch of rows is formed up front (a group of n completions is n rows with
the same prompt), prompts are left-padded to the longest one, and one
contiguous KV region of `longest prompt + max_tokens` is held per row. The
batch decodes until its slowest row is done; finished rows keep occupying
their slot and their compute. No new work joins until the batch drains.
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from fanout.costmodel import ModelClock, WallClock
from fanout.engine import Completion, Stats, step_work
from fanout.model import EOS, GPT
from fanout.sampler import sample
from fanout.sequence import Request


class StaticBatchEngine:
    def __init__(self, model: GPT, max_rows: int, max_model_len: int = 1024, clock: str = "wall"):
        self.model = model
        self._clock_kind = clock
        self.max_rows = max_rows
        self.max_model_len = max_model_len
        cfg = model.cfg
        dtype = next(model.parameters()).dtype
        shape = (cfg.n_layer, max_rows, cfg.n_head, max_model_len, cfg.head_dim)
        self.k = torch.empty(shape, dtype=dtype).fill_(0)  # touch pages now, not mid-run
        self.v = torch.empty(shape, dtype=dtype).fill_(0)
        self.stats = Stats()
        self.completions: list[Completion] = []
        self.clock = self._new_clock()
        self.logit_log: dict[tuple[int, int], list[torch.Tensor]] | None = None  # (request, index) -> logits

    def _new_clock(self) -> WallClock | ModelClock:
        return ModelClock() if self._clock_kind == "model" else WallClock()

    def now(self) -> float:
        return self.clock.now()

    def _take_batch(self, queue: list[Request]) -> list[Request]:
        """Whole requests, in order, while their rows fit."""
        batch, rows = [], 0
        while queue and rows + queue[0].n <= self.max_rows:
            rows += queue[0].n
            batch.append(queue.pop(0))
        if not batch and queue:
            raise ValueError("a single request has more completions than max_rows")
        return batch

    @torch.no_grad()
    def _run_batch(self, reqs: list[Request]) -> None:
        m, st = self.model, self.stats
        rows = [(r, i) for r in reqs for i in range(r.n)]
        B = len(rows)
        H, Dh = m.cfg.n_head, m.cfg.head_dim
        P = max(len(r.prompt) for r, _ in rows)
        cap = max(r.params.max_tokens for r, _ in rows)
        if P + cap > self.max_model_len:
            raise ValueError("prompt + max_tokens exceeds max_model_len")
        pad = torch.tensor([P - len(r.prompt) for r, _ in rows])
        tokens = torch.zeros(B, P, dtype=torch.long)
        for b, (r, _) in enumerate(rows):
            tokens[b, P - len(r.prompt) :] = torch.tensor(r.prompt)
        gens = [torch.Generator().manual_seed(r.seeds[i]) for r, i in rows]
        temps = [r.params.temperature for r, _ in rows]
        top_ps = [r.params.top_p for r, _ in rows]

        ar = torch.arange(P)
        pos = (ar.unsqueeze(0) - pad.unsqueeze(1)).clamp(min=0)
        key_ok = ar.unsqueeze(0) >= pad.unsqueeze(1)  # [B, P]
        # Pad queries attend to themselves, so no mask row is empty: depending on
        # the PyTorch version an empty row comes back as NaN or zeros, and a NaN
        # key poisons every query that reads the cache, masked or not.
        mask = torch.tril(torch.ones(P, P, dtype=torch.bool)) & (key_ok.unsqueeze(1) | torch.eye(P, dtype=torch.bool))
        mask = mask.unsqueeze(1)

        x = m.wte(tokens)
        for li, blk in enumerate(m.blocks):
            q, k, v = blk.qkv(blk.ln1(x)).view(B, P, 3, H, Dh).unbind(2)
            q, k = m.rotary(q, pos), m.rotary(k, pos)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            self.k[li, :B, :, :P] = k
            self.v[li, :B, :, :P] = v
            att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + blk.proj(att.transpose(1, 2).reshape(B, P, -1))
            x = x + blk.mlp(blk.ln2(x))
        logits = m.lm_head(x[:, -1])

        st.steps += 1
        st.work.append(step_work([(P, 0)] * B))
        self.clock.step(st.work[-1])
        st.tokens_computed += B * P
        st.prompt_tokens_computed += sum(len(r.prompt) for r, _ in rows)
        st.padded_token_slots += int(pad.sum())
        held = B * (P + cap)

        out = [[] for _ in rows]
        first = [0.0] * B
        active = list(range(B))
        cur = P
        while True:
            if self.logit_log is not None:
                for b in active:
                    r, i = rows[b]
                    self.logit_log.setdefault((r.request_id, i), []).append(logits[b].clone())
            toks = sample(logits[active], [temps[b] for b in active], [top_ps[b] for b in active], [gens[b] for b in active])
            now = self.now()
            still = []
            for b, t in zip(active, toks):
                r, i = rows[b]
                out[b].append(t)
                st.generated_tokens += 1
                if len(out[b]) == 1:
                    first[b] = now
                if len(out[b]) >= r.stop_length(i) or (t == EOS and not r.params.ignore_eos):
                    self.completions.append(Completion(r.request_id, i, out[b], r.arrival, first[b], now, 0))
                else:
                    still.append(b)
            active = still
            if not active:
                # Live tokens peak at the end of a batch; held is fixed for its whole life.
                live = sum(len(r.prompt) + len(o) for (r, _), o in zip(rows, out))
                if held > st.peak_kv_tokens or (held == st.peak_kv_tokens and live > st.live_at_peak):
                    st.peak_kv_tokens, st.live_at_peak = held, live
                break
            # Every row runs, finished or not: that is what static batching costs.
            last = torch.tensor([out[b][-1] if out[b] else 0 for b in range(B)])
            p = (cur - pad).unsqueeze(1)
            x = m.wte(last).unsqueeze(1)
            dmask = (torch.arange(cur + 1).unsqueeze(0) >= pad.unsqueeze(1)).view(B, 1, 1, cur + 1)
            for li, blk in enumerate(m.blocks):
                q, k, v = blk.qkv(blk.ln1(x)).view(B, 1, 3, H, Dh).unbind(2)
                q, k = m.rotary(q, p), m.rotary(k, p)
                self.k[li, :B, :, cur] = k[:, 0]
                self.v[li, :B, :, cur] = v[:, 0]
                att = F.scaled_dot_product_attention(
                    q.transpose(1, 2), self.k[li, :B, :, : cur + 1], self.v[li, :B, :, : cur + 1], attn_mask=dmask
                )
                x = x + blk.proj(att.transpose(1, 2).reshape(B, 1, -1))
                x = x + blk.mlp(blk.ln2(x))
            logits = m.lm_head(x[:, 0])
            st.steps += 1
            st.work.append(step_work([(1, cur)] * B))
            self.clock.step(st.work[-1])
            st.tokens_computed += B
            st.padded_token_slots += B - len(active)
            cur += 1
            st.trace.append((self.now(), len(active), held))

    def run_offline(self, requests: list[Request]) -> list[Completion]:
        self.clock = self._new_clock()
        t0 = time.perf_counter()
        queue = list(requests)
        while queue:
            self._run_batch(self._take_batch(queue))
        self.stats.wall_seconds = time.perf_counter() - t0
        return self.completions

    def run_online(self, requests: list[Request]) -> list[Completion]:
        pending = sorted(requests, key=lambda r: r.arrival)
        self.clock = self._new_clock()
        t0 = time.perf_counter()
        while pending:
            arrived = [r for r in pending if r.arrival <= self.now()]
            if not arrived:
                self.clock.wait_until(pending[0].arrival)
                continue
            batch = self._take_batch(arrived)
            for r in batch:
                pending.remove(r)
            self._run_batch(batch)
        self.stats.wall_seconds = time.perf_counter() - t0
        return self.completions
