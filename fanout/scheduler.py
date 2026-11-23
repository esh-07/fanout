"""Continuous-batching scheduler over a paged KV cache.

Every step, sequences already running are served first, oldest first: each
decode gets one token and an in-progress chunked prefill gets whatever is left
of the step's token budget. If a sequence needs a block and none is free, the
newest running sequence is preempted (its blocks are dropped and it will be
recomputed later). Only when nothing was preempted are waiting sequences
admitted, FCFS, as far as the token budget, seat limit and free blocks allow.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from fanout.block_manager import BlockAllocator
from fanout.sequence import Sequence, Status


@dataclass(frozen=True)
class SchedulerConfig:
    block_size: int = 16
    max_num_seqs: int = 128
    max_batched_tokens: int = 512
    max_model_len: int = 1024
    # Reserve prompt + max_tokens at admission, as an engine with one
    # contiguous KV region per sequence must. Never preempts (the engine
    # rejects requests longer than max_model_len), wastes memory.
    reserve_full: bool = False
    prefix_cache: bool = False
    # Publish a block's hash as soon as it is allocated for a chunk that will
    # fill it, instead of after the forward pass. Safe because every layer
    # writes this step's K/V before any attention in that layer reads the
    # cache, so a sibling admitted later in the same step can already hit it.
    cache_on_allocate: bool = False
    watermark: float = 0.01  # fraction of blocks admission leaves free for running decodes


@dataclass
class Scheduled:
    seq: Sequence
    num_tokens: int


@dataclass
class SchedulerOutput:
    scheduled: list[Scheduled] = field(default_factory=list)
    copies: list[tuple[int, int]] = field(default_factory=list)  # copy-on-write (src, dst)
    preempted: list[Sequence] = field(default_factory=list)
    prefix_hit_tokens: int = 0


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


class Scheduler:
    def __init__(self, cfg: SchedulerConfig, allocator: BlockAllocator):
        self.cfg = cfg
        self.alloc = allocator
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self._watermark_blocks = int(cfg.watermark * allocator.num_blocks)

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    # ------------------------------------------------------------------ schedule

    def schedule(self) -> SchedulerOutput:
        out = SchedulerOutput()
        n_decode = sum(1 for s in self.running if s.num_tokens - s.num_computed == 1)
        prefill_budget = max(self.cfg.max_batched_tokens - n_decode, 0)

        i = 0
        while i < len(self.running):
            seq = self.running[i]
            remaining = seq.num_tokens - seq.num_computed
            n = 1 if remaining == 1 else min(remaining, prefill_budget)
            if n == 0:
                i += 1
                continue
            preempted_self = False
            while not self._try_append(seq, n, out):
                victim = self.running[-1]
                self._preempt(victim)
                out.preempted.append(victim)
                if victim is seq:
                    preempted_self = True
                    break
            if preempted_self:
                break  # seq was the last running sequence, nothing left to visit
            out.scheduled.append(Scheduled(seq, n))
            if remaining > 1:
                prefill_budget -= n
            i += 1

        if not out.preempted:
            self._admit(out, prefill_budget)
        return out

    def _try_append(self, seq: Sequence, n: int, out: SchedulerOutput) -> bool:
        """Make room for tokens [num_computed, num_computed + n) in seq's blocks."""
        bs = self.cfg.block_size
        nc = seq.num_computed
        first = nc // bs
        cow = first < len(seq.block_table) and self.alloc.ref_count[seq.block_table[first]] > 1
        new = max(0, cdiv(nc + n, bs) - len(seq.block_table))
        if self.alloc.num_free < new + cow:
            return False
        if cow:
            # Another sequence still reads this block; write into a private copy.
            old = seq.block_table[first]
            dst = self.alloc.allocate()
            out.copies.append((old, dst))
            self.alloc.decref(old)
            seq.block_table[first] = dst
        seq.block_table.extend(self.alloc.allocate() for _ in range(new))
        self._publish(seq, nc + n)
        return True

    def _admit(self, out: SchedulerOutput, prefill_budget: int) -> None:
        bs = self.cfg.block_size
        seats = sum(s.seats for s in self.running)
        # Every seat can become a decode in the same step (a group parent forks
        # into all of its children at once), so seats beyond the token budget
        # would let decodes alone overrun it.
        seat_cap = min(self.cfg.max_num_seqs, self.cfg.max_batched_tokens)
        while self.waiting and prefill_budget > 0:
            seq = self.waiting[0]
            if seats + seq.seats > seat_cap:
                break
            hits = self._prefix_lookup(seq) if self.cfg.prefix_cache else []
            nc = len(hits) * bs
            n = min(seq.num_tokens - nc, prefill_budget)
            if self.cfg.reserve_full:
                need = cdiv(seq.prompt_len + seq.request.params.max_tokens, bs) - len(hits)
            else:
                need = cdiv(nc + n, bs) - len(hits)
            revived = sum(1 for b in hits if self.alloc.ref_count[b] == 0)
            # A group parent turns into fork_n sequences that each need a block
            # almost immediately (copy-on-write or a fresh one).
            headroom = seq.fork_n + self._watermark_blocks
            if self.alloc.num_free < need + revived + headroom:
                break
            for b in hits:
                self.alloc.incref(b)
            seq.block_table = hits + [self.alloc.allocate() for _ in range(need)]
            seq.num_computed = nc
            self._publish(seq, nc + n)
            out.prefix_hit_tokens += nc
            self.waiting.popleft()
            seq.status = Status.RUNNING
            self.running.append(seq)
            seats += seq.seats
            out.scheduled.append(Scheduled(seq, n))
            prefill_budget -= n

    # ------------------------------------------------------------- transitions

    def _release(self, seq: Sequence) -> None:
        # Tail first, so the prefix cache's LRU evicts a prefix's last blocks
        # before its first ones; a hash chain is useless without its head.
        for b in reversed(seq.block_table):
            self.alloc.decref(b)
        seq.block_table = []

    def _preempt(self, seq: Sequence) -> None:
        self.running.remove(seq)
        self._release(seq)
        seq.num_computed = 0
        seq.preemptions += 1
        seq.status = Status.WAITING
        self.waiting.appendleft(seq)

    def finish(self, seq: Sequence) -> None:
        self.running.remove(seq)
        self._release(seq)
        seq.status = Status.FINISHED

    def fork(self, parent: Sequence, children: list[Sequence]) -> None:
        """Replace a prefilled group parent by its children, sharing every block."""
        for c in children:
            for b in c.block_table:
                self.alloc.incref(b)
        i = self.running.index(parent)
        self.running[i : i + 1] = children
        self._release(parent)
        parent.status = Status.FINISHED

    def on_computed(self, seq: Sequence, n: int) -> None:
        old = seq.num_computed
        seq.num_computed = old + n
        seq.high_water = max(seq.high_water, seq.num_computed)
        if self.cfg.prefix_cache:
            bs = self.cfg.block_size
            full = seq.num_computed // bs
            self._extend_hashes(seq, full)
            for i in range(old // bs, full):
                self.alloc.register(seq.block_table[i], seq.block_hashes[i])

    # ------------------------------------------------------------ prefix cache

    def _publish(self, seq: Sequence, upto_tokens: int) -> None:
        if not (self.cfg.prefix_cache and self.cfg.cache_on_allocate):
            return
        full = upto_tokens // self.cfg.block_size
        self._extend_hashes(seq, full)
        for i in range(full):
            self.alloc.register(seq.block_table[i], seq.block_hashes[i])

    def _extend_hashes(self, seq: Sequence, upto: int) -> None:
        bs = self.cfg.block_size
        while len(seq.block_hashes) < upto:
            i = len(seq.block_hashes)
            prev = seq.block_hashes[-1] if i else 0
            seq.block_hashes.append(hash((prev, tuple(seq.tokens[i * bs : (i + 1) * bs]))))

    def _prefix_lookup(self, seq: Sequence) -> list[int]:
        # Always leave at least one token to compute: its logits are what we sample from.
        usable = (seq.num_tokens - 1) // self.cfg.block_size
        self._extend_hashes(seq, usable)
        hits = []
        for h in seq.block_hashes[:usable]:
            b = self.alloc.lookup(h)
            if b is None:
                break
            hits.append(b)
        return hits
