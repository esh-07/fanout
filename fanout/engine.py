"""The paged engine: scheduler + runner + sampler, and the offline/online run loops."""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import torch

from fanout.block_manager import BlockAllocator
from fanout.costmodel import ModelClock, WallClock
from fanout.kv_cache import PagedKVCache
from fanout.model import EOS, GPT
from fanout.runner import PagedRunner
from fanout.sampler import sample
from fanout.scheduler import Scheduler, SchedulerConfig
from fanout.sequence import Request, Sequence


@dataclass
class Completion:
    request_id: int
    index: int
    tokens: list[int]
    arrival: float
    first_token: float
    finish: float
    preemptions: int


@dataclass
class Stats:
    steps: int = 0
    tokens_computed: int = 0  # every position run through the model
    prompt_tokens_computed: int = 0
    recomputed_tokens: int = 0  # positions computed before and lost to preemption
    generated_tokens: int = 0
    padded_token_slots: int = 0  # filled in by engines that pad (static batching)
    preemptions: int = 0
    cow_copies: int = 0
    gathered_blocks: int = 0
    prefix_hit_tokens: int = 0
    peak_kv_tokens: int = 0  # KV slots held (allocated or reserved) at peak
    live_at_peak: int = 0  # of those, slots holding a real token
    wall_seconds: float = 0.0
    trace: list[tuple[float, int, int]] = field(default_factory=list)  # (t, running seqs, kv slots held)
    # Per-step work, for replaying a run through a cost model (fanout/costmodel.py):
    # (decode rows, sum of decode context lengths, prefill tokens, prefill query-key pairs, prefill keys read)
    work: list[tuple[int, int, int, int, int]] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k not in ("trace", "work")}
        d["generated_tok_per_s"] = self.generated_tokens / self.wall_seconds if self.wall_seconds else 0.0
        return d


def step_work(chunks) -> tuple[int, int, int, int, int]:
    """Summarize one step from (tokens, start position) per scheduled chunk."""
    nd = dctx = npf = pairs = keys = 0
    for n, p0 in chunks:
        if n == 1:
            nd += 1
            dctx += p0 + 1
        else:
            npf += n
            pairs += n * p0 + n * (n + 1) // 2
            keys += p0 + n
    return nd, dctx, npf, pairs, keys


@dataclass(frozen=True)
class EngineConfig:
    num_blocks: int = 2048
    block_size: int = 16
    max_num_seqs: int = 128
    max_batched_tokens: int = 512
    max_model_len: int = 1024
    reserve_full: bool = False
    fork: bool = False  # prefill each group's prompt once and fork it into n sequences
    prefix_cache: bool = False
    cache_on_allocate: bool = False
    bucket_slack: float | None = 1.3
    check_writes: bool = False  # assert that no step writes into a shared block (tests)


class Engine:
    def __init__(self, model: GPT, cfg: EngineConfig = EngineConfig(), clock: str = "wall"):
        self.model = model
        self.cfg = cfg
        self._clock_kind = clock
        dtype = next(model.parameters()).dtype
        self.alloc = BlockAllocator(cfg.num_blocks)
        self.cache = PagedKVCache(model.cfg, cfg.num_blocks, cfg.block_size, dtype)
        self.scheduler = Scheduler(
            SchedulerConfig(
                block_size=cfg.block_size,
                max_num_seqs=cfg.max_num_seqs,
                max_batched_tokens=cfg.max_batched_tokens,
                max_model_len=cfg.max_model_len,
                reserve_full=cfg.reserve_full,
                prefix_cache=cfg.prefix_cache,
                cache_on_allocate=cfg.cache_on_allocate,
            ),
            self.alloc,
        )
        self.runner = PagedRunner(model, self.cache, cfg.bucket_slack)
        self.stats = Stats()
        self._ids = itertools.count()
        self.clock = self._new_clock()
        self.completions: list[Completion] = []
        self.logit_log: dict[tuple[int, int], list[torch.Tensor]] | None = None  # (request, index) -> logits

    def _new_clock(self) -> WallClock | ModelClock:
        return ModelClock() if self._clock_kind == "model" else WallClock()

    def now(self) -> float:
        return self.clock.now()

    def add_request(self, req: Request) -> None:
        limit = min(self.cfg.max_model_len, self.model.cfg.max_position)
        if len(req.prompt) + req.params.max_tokens > limit:
            raise ValueError("prompt + max_tokens exceeds max_model_len")
        if req.n > 1 and self.cfg.fork:
            self.scheduler.add(Sequence(next(self._ids), req, completion=None, fork_n=req.n))
        else:
            for i in range(req.n):
                self.scheduler.add(Sequence(next(self._ids), req, completion=i))

    def has_work(self) -> bool:
        return self.scheduler.has_work()

    def step(self) -> None:
        sched = self.scheduler.schedule()
        st = self.stats
        st.preemptions += len(sched.preempted)
        st.prefix_hit_tokens += sched.prefix_hit_tokens
        if not sched.scheduled:
            if self.scheduler.running or not self.scheduler.waiting:
                return
            raise RuntimeError("waiting sequence can never be admitted (KV pool or budget too small)")
        for src, dst in sched.copies:
            self.cache.copy_block(src, dst)
            self.alloc.filled[dst] = self.alloc.filled[src]
        st.cow_copies += len(sched.copies)
        if self.cfg.check_writes:
            self._check_writes(sched.scheduled)

        logits, rows = self.runner.execute(sched.scheduled)

        st.steps += 1
        work = step_work((s.num_tokens, s.seq.num_computed) for s in sched.scheduled)
        st.work.append(work)
        self.clock.step(work)
        for s in sched.scheduled:
            seq, n, p0 = s.seq, s.num_tokens, s.seq.num_computed
            st.tokens_computed += n
            st.prompt_tokens_computed += max(0, min(p0 + n, seq.prompt_len) - p0)
            st.recomputed_tokens += max(0, min(p0 + n, seq.high_water) - p0)
            self.scheduler.on_computed(seq, n)

        # A group parent that just finished prefill becomes n children, all
        # sampling their first token from the parent's last logits row.
        targets: list[Sequence] = []
        row_of: list[int] = []
        for r, seq in enumerate(rows):
            if seq.fork_n:
                children = [seq.child(next(self._ids), i) for i in range(seq.fork_n)]
                self.scheduler.fork(seq, children)
                targets.extend(children)
                row_of.extend([r] * len(children))
            else:
                targets.append(seq)
                row_of.append(r)
        if not targets:
            self._record_trace()
            return
        logits = logits[torch.tensor(row_of)]
        toks = sample(
            logits,
            [t.request.params.temperature for t in targets],
            [t.request.params.top_p for t in targets],
            [t.generator for t in targets],
        )
        now = self.now()
        for r, (seq, tok) in enumerate(zip(targets, toks)):
            if self.logit_log is not None:
                self.logit_log.setdefault((seq.request.request_id, seq.completion), []).append(logits[r].clone())
            seq.tokens.append(tok)
            st.generated_tokens += 1
            if seq.first_token_time is None:
                seq.first_token_time = now
            done = seq.num_generated >= seq.stop_length or (tok == EOS and not seq.request.params.ignore_eos)
            if done:
                seq.finish_time = now
                self.scheduler.finish(seq)
                self.completions.append(
                    Completion(
                        seq.request.request_id, seq.completion, seq.tokens[seq.prompt_len :],
                        seq.request.arrival, seq.first_token_time, now, seq.preemptions,
                    )
                )
        self._record_trace()

    def _record_trace(self) -> None:
        st = self.stats
        held = self.alloc.num_used * self.cfg.block_size
        if held >= st.peak_kv_tokens:
            st.peak_kv_tokens = held
            st.live_at_peak = self._live_tokens()
        st.trace.append((self.now(), len(self.scheduler.running), held))

    def _live_tokens(self) -> int:
        """KV slots holding a real token, counting shared blocks once."""
        bs = self.cfg.block_size
        filled: dict[int, int] = {}
        for s in self.scheduler.running:
            for i, b in enumerate(s.block_table):
                f = min(bs, max(0, s.num_computed - i * bs))
                if f > filled.get(b, 0):
                    filled[b] = f
        return sum(filled.values())

    def _check_writes(self, scheduled) -> None:
        """A block other sequences can read may gain new slots (an eagerly
        published prefix block being filled) but must never have a slot it
        already holds overwritten. Copy-on-write exists to guarantee this.
        Each write marks its slot filled before the next one is checked, so two
        sharers writing the same slot in one step trip the assert too."""
        bs = self.cfg.block_size
        a = self.alloc
        for s in scheduled:
            seq = s.seq
            for p in range(seq.num_computed, seq.num_computed + s.num_tokens):
                b, off = seq.block_table[p // bs], p % bs
                if a.ref_count[b] > 1:
                    assert off >= a.filled[b], f"overwrote slot {off} of shared block {b}"
                a.filled[b] = max(a.filled[b], off + 1)

    # ------------------------------------------------------------------ loops

    def run_offline(self, requests: list[Request]) -> list[Completion]:
        self.clock = self._new_clock()
        t0 = time.perf_counter()
        for r in requests:
            self.add_request(r)
        while self.has_work():
            self.step()
        self.stats.wall_seconds = time.perf_counter() - t0
        self.stats.gathered_blocks = self.runner.gathered_blocks
        return self.completions

    def run_online(self, requests: list[Request]) -> list[Completion]:
        """Requests become visible at `request.arrival` seconds on the engine's clock."""
        pending = sorted(requests, key=lambda r: r.arrival)
        self.clock = self._new_clock()
        t0 = time.perf_counter()
        i = 0
        while i < len(pending) or self.has_work():
            now = self.now()
            while i < len(pending) and pending[i].arrival <= now:
                self.add_request(pending[i])
                i += 1
            if self.has_work():
                self.step()
            elif i < len(pending):
                self.clock.wait_until(pending[i].arrival)
        self.stats.wall_seconds = time.perf_counter() - t0
        self.stats.gathered_blocks = self.runner.gathered_blocks
        return self.completions
