from __future__ import annotations

import enum
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 512  # the cap a scheduler is allowed to plan around
    ignore_eos: bool = False


@dataclass
class Request:
    """A prompt that wants `len(seeds)` completions; a GRPO group when that is > 1.

    `stop_lengths[i]`, when given, ends completion i after exactly that many
    tokens. It stands in for EOS so that output lengths (and therefore cost) do
    not depend on how well the model is trained. Schedulers never read it: they
    only know `params.max_tokens`, as a real server would.
    """

    request_id: int
    prompt: list[int]
    params: SamplingParams
    seeds: list[int]
    stop_lengths: list[int] | None = None
    arrival: float = 0.0

    @property
    def n(self) -> int:
        return len(self.seeds)

    def stop_length(self, i: int) -> int:
        if self.stop_lengths is None:
            return self.params.max_tokens
        return min(self.stop_lengths[i], self.params.max_tokens)


class Status(enum.Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


class Sequence:
    """One completion stream, or a group parent that has not been forked yet.

    `num_computed` counts tokens whose K/V are in the cache. Prefill, chunked
    prefill, decode and recompute after preemption are all the same operation:
    run tokens[num_computed:] through the model.
    """

    def __init__(self, seq_id: int, request: Request, completion: int | None, fork_n: int = 0):
        self.seq_id = seq_id
        self.request = request
        self.prompt_len = len(request.prompt)
        self.tokens: list[int] = list(request.prompt)
        self.completion = completion  # index into request.seeds; None for an unforked parent
        self.fork_n = fork_n
        self.num_computed = 0
        self.high_water = 0  # most tokens ever computed; anything below it is recompute
        self.block_table: list[int] = []
        self.block_hashes: list[int] = []
        self.status = Status.WAITING
        self.generator: torch.Generator | None = None
        if completion is not None:
            self.generator = torch.Generator().manual_seed(request.seeds[completion])
        self.preemptions = 0
        self.first_token_time: float | None = None
        self.finish_time: float | None = None

    @property
    def num_tokens(self) -> int:
        return len(self.tokens)

    @property
    def num_generated(self) -> int:
        return len(self.tokens) - self.prompt_len

    @property
    def seats(self) -> int:
        return self.fork_n if self.fork_n else 1

    @property
    def stop_length(self) -> int:
        assert self.completion is not None
        return self.request.stop_length(self.completion)

    def child(self, seq_id: int, completion: int) -> "Sequence":
        """A forked completion that shares this sequence's tokens and blocks."""
        c = Sequence(seq_id, self.request, completion)
        c.num_computed = c.high_water = self.num_computed
        c.block_table = list(self.block_table)
        c.block_hashes = list(self.block_hashes)
        c.status = Status.RUNNING
        return c
