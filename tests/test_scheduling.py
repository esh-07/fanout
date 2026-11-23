import random
from dataclasses import replace

import pytest
import torch

from fanout.engine import Engine, EngineConfig
from fanout.runner import length_buckets
from fanout.scheduler import Scheduler, cdiv
from fanout.sequence import Request, SamplingParams
from tests.conftest import by_key, make_requests


class _Spy(Engine):
    """Records what the scheduler hands the runner each step."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.steps_seen = []
        inner = self.scheduler.schedule

        def spy():
            out = inner()
            self.steps_seen.append(
                (sum(s.num_tokens for s in out.scheduled), sum(s.seats for s in self.scheduler.running))
            )
            return out

        self.scheduler.schedule = spy


def test_budget_and_seat_limits_hold_every_step(model64):
    cfg = EngineConfig(num_blocks=128, block_size=4, max_batched_tokens=16, max_num_seqs=8, fork=True)
    eng = _Spy(model64, cfg)
    eng.run_offline(make_requests(3, n_req=8))
    assert eng.steps_seen
    for tokens, seats in eng.steps_seen:
        assert tokens <= cfg.max_batched_tokens
        assert seats <= cfg.max_num_seqs


def test_forked_groups_stay_within_a_small_token_budget(model64):
    """Two groups fork in the same step; their children's decodes alone would
    be twice the budget if both were admitted."""
    params = SamplingParams(temperature=1.0, max_tokens=6, ignore_eos=True)
    reqs = [Request(r, [7 + r, 9], params, seeds=[10 * r + i for i in range(4)]) for r in range(2)]
    cfg = EngineConfig(num_blocks=64, block_size=4, max_batched_tokens=4, max_num_seqs=8, fork=True)
    eng = _Spy(model64, cfg)
    got = by_key(eng.run_offline(reqs))
    assert got == by_key(Engine(model64, replace(cfg, fork=False)).run_offline(reqs))
    assert all(tokens <= cfg.max_batched_tokens for tokens, _ in eng.steps_seen)
    # a group with more completions than the budget can ever decode at once is never admitted
    with pytest.raises(RuntimeError):
        Engine(model64, cfg).run_offline([Request(0, [7, 9], params, seeds=list(range(8)))])


def test_long_prompt_is_chunked(model64):
    params = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)
    req = Request(0, list(range(100)), params, seeds=[0])
    eng = _Spy(model64, EngineConfig(num_blocks=64, block_size=4, max_batched_tokens=16, max_num_seqs=4))
    eng.run_offline([req])
    assert [t for t, _ in eng.steps_seen[:7]] == [16] * 6 + [4]
    assert eng.stats.prompt_tokens_computed == 100


def test_fork_prefills_each_prompt_once(model64):
    reqs = make_requests(4, n_req=5, group=4)
    base = EngineConfig(num_blocks=256, block_size=4, max_batched_tokens=32, max_num_seqs=20)
    plain, forked = Engine(model64, base), Engine(model64, replace(base, fork=True))
    a, b = by_key(plain.run_offline(reqs)), by_key(forked.run_offline(reqs))
    assert a == b
    prompt_total = sum(len(r.prompt) for r in reqs)
    assert plain.stats.prompt_tokens_computed == 4 * prompt_total
    assert forked.stats.prompt_tokens_computed == prompt_total
    assert forked.stats.cow_copies > 0
    assert forked.stats.peak_kv_tokens < plain.stats.peak_kv_tokens


def test_reserve_never_preempts_and_holds_more(model64):
    reqs = make_requests(5)
    base = EngineConfig(num_blocks=60, block_size=4, max_batched_tokens=16, max_num_seqs=8)
    paged, reserved = Engine(model64, base), Engine(model64, replace(base, reserve_full=True))
    assert by_key(paged.run_offline(reqs)) == by_key(reserved.run_offline(reqs))
    assert reserved.stats.preemptions == 0
    # reserving for max_tokens means far fewer sequences fit at once
    assert max(n for _, n, _ in reserved.stats.trace) < max(n for _, n, _ in paged.stats.trace)


def test_prefix_cache_reuses_shared_prompt(model64):
    params = SamplingParams(temperature=0.5, max_tokens=10, ignore_eos=True)
    shared = list(range(50, 90))
    reqs = [Request(i, shared + [i], params, seeds=[i]) for i in range(4)]
    eng = Engine(model64, EngineConfig(num_blocks=64, block_size=4, max_batched_tokens=48, max_num_seqs=1, prefix_cache=True))
    eng.run_offline(reqs)
    # requests run one at a time, so requests 1..3 find all 10 full prompt blocks cached
    assert eng.stats.prefix_hit_tokens == 3 * 40


def test_prefix_cache_cuts_recompute_after_preemption(model64):
    params = SamplingParams(temperature=1.0, max_tokens=24, ignore_eos=True)
    reqs = [Request(i, list(range(10 + 20 * i, 30 + 20 * i)), params, seeds=[i]) for i in range(3)]
    base = EngineConfig(num_blocks=24, block_size=4, max_batched_tokens=64, max_num_seqs=3)
    plain, cached = Engine(model64, base), Engine(model64, replace(base, prefix_cache=True))
    assert by_key(plain.run_offline(reqs)) == by_key(cached.run_offline(reqs))
    assert plain.stats.preemptions > 0 and cached.stats.preemptions > 0
    # distinct prompts, one sample each, so every hit is a resumed sequence finding its own blocks
    assert cached.stats.prefix_hit_tokens > 0
    assert cached.stats.recomputed_tokens < plain.stats.recomputed_tokens


def test_request_longer_than_max_model_len_is_rejected(model64):
    params = SamplingParams(temperature=0.0, max_tokens=40, ignore_eos=True)
    for reserve in (False, True):
        eng = Engine(model64, EngineConfig(num_blocks=64, block_size=4, max_model_len=32, reserve_full=reserve))
        with pytest.raises(ValueError, match="max_model_len"):
            eng.add_request(Request(0, list(range(20)), params, seeds=[0]))


def test_request_that_cannot_fit_raises(model64):
    params = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)
    eng = Engine(model64, EngineConfig(num_blocks=4, block_size=4, max_batched_tokens=64))
    with pytest.raises(RuntimeError):
        eng.run_offline([Request(0, list(range(40)), params, seeds=[0])])


@pytest.mark.parametrize("fork", [False, True])
def test_output_independent_of_batch_companions(model64, fork):
    rng = random.Random(0)
    params = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=24, ignore_eos=True)
    target = Request(0, [rng.randrange(256) for _ in range(23)], params, seeds=[11, 12, 13], stop_lengths=[24, 5, 17])
    cfg = EngineConfig(num_blocks=48, block_size=4, max_batched_tokens=16, max_num_seqs=10, fork=fork)
    alone = by_key(Engine(model64, cfg).run_offline([target]))
    for trial in range(3):
        others = make_requests(100 + trial, n_req=5)
        for o in others:
            o.request_id += 1
        eng = Engine(model64, cfg)
        reqs = others[:2] + [target] + others[2:]
        got = by_key(eng.run_offline(reqs))
        assert {k: v for k, v in got.items() if k[0] == 0} == alone


def test_length_buckets():
    assert length_buckets([], 1.3) == []
    assert length_buckets([5, 5, 5], 1.3) == [(0, 3)]
    spans = length_buckets([1, 1, 2, 2, 10, 11, 40], 1.3)
    assert spans[0][0] == 0 and spans[-1][1] == 7
    assert all(lo < hi for lo, hi in spans)
    nb = [1, 1, 2, 2, 10, 11, 40]
    for lo, hi in spans:
        seg = nb[lo:hi]
        assert len(seg) == 1 or max(seg) * len(seg) <= 1.3 * sum(seg) + max(seg)


def test_eager_publish_lets_siblings_share_within_a_step(model64):
    """Hashes published after the forward pass are too late for siblings that
    are admitted in the same step; publishing at allocation is not."""
    params = SamplingParams(temperature=1.0, max_tokens=8, ignore_eos=True)
    req = Request(0, list(range(10, 50)), params, seeds=[1, 2, 3, 4])
    base = EngineConfig(num_blocks=128, block_size=4, max_batched_tokens=256, max_num_seqs=8, prefix_cache=True)
    late, eager = Engine(model64, base), Engine(model64, replace(base, cache_on_allocate=True))
    assert by_key(late.run_offline([req])) == by_key(eager.run_offline([req]))
    assert late.stats.prefix_hit_tokens == 0
    assert eager.stats.prefix_hit_tokens == 3 * 36  # 9 full blocks (the 40th token is always recomputed)


def test_write_checker_catches_missing_copy_on_write(model64, monkeypatch):
    """With copy-on-write switched off, forked siblings all append into the
    shared partial block in the same step; check_writes must say so itself."""

    def append_without_cow(self, seq, n, out):
        new = max(0, cdiv(seq.num_computed + n, self.cfg.block_size) - len(seq.block_table))
        if self.alloc.num_free < new:
            return False
        seq.block_table.extend(self.alloc.allocate() for _ in range(new))
        return True

    monkeypatch.setattr(Scheduler, "_try_append", append_without_cow)
    params = SamplingParams(temperature=1.0, max_tokens=8, ignore_eos=True)
    cfg = EngineConfig(num_blocks=32, block_size=4, max_batched_tokens=16, max_num_seqs=4, fork=True, check_writes=True)
    with pytest.raises(AssertionError, match="overwrote slot"):
        Engine(model64, cfg).run_offline([Request(0, [1, 2, 3, 4, 5], params, seeds=[1, 2, 3])])
