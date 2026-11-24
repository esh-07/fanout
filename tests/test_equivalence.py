"""Every engine must produce exactly what the no-cache reference produces.

The model is float64 so that equality of sampled tokens is a fair thing to
demand: in float32, different batch shapes change reduction order and can
flip a sample that sits right on a CDF boundary.
"""

from dataclasses import replace

import pytest
import torch

from fanout.engine import Engine, EngineConfig
from fanout.reference import reference_generate
from fanout.static import StaticBatchEngine
from tests.conftest import by_key, make_requests

PAGED_CONFIGS = {
    "paged": EngineConfig(num_blocks=128, block_size=4, max_batched_tokens=16, max_num_seqs=8),
    "paged-bs1": EngineConfig(num_blocks=512, block_size=1, max_batched_tokens=9, max_num_seqs=5),
    "paged-bs16": EngineConfig(num_blocks=64, block_size=16, max_batched_tokens=64, max_num_seqs=12),
    "paged-tight": EngineConfig(num_blocks=36, block_size=4, max_batched_tokens=16, max_num_seqs=8),
    "fork": EngineConfig(num_blocks=128, block_size=4, max_batched_tokens=16, max_num_seqs=9, fork=True),
    "fork-tight": EngineConfig(num_blocks=34, block_size=4, max_batched_tokens=16, max_num_seqs=9, fork=True),
    "prefix": EngineConfig(num_blocks=128, block_size=4, max_batched_tokens=16, max_num_seqs=8, prefix_cache=True),
    "prefix-tight": EngineConfig(num_blocks=36, block_size=4, max_batched_tokens=16, max_num_seqs=8, prefix_cache=True),
    "prefix-eager": EngineConfig(
        num_blocks=128, block_size=4, max_batched_tokens=64, max_num_seqs=8, prefix_cache=True, cache_on_allocate=True
    ),
    "prefix-eager-tight": EngineConfig(
        num_blocks=36, block_size=4, max_batched_tokens=16, max_num_seqs=8, prefix_cache=True, cache_on_allocate=True
    ),
    "fork-prefix-tight": EngineConfig(
        num_blocks=34, block_size=4, max_batched_tokens=16, max_num_seqs=9, fork=True, prefix_cache=True
    ),
    "fork-prefix-eager-tight": EngineConfig(
        num_blocks=34, block_size=4, max_batched_tokens=16, max_num_seqs=9, fork=True, prefix_cache=True,
        cache_on_allocate=True,
    ),
    "reserve": EngineConfig(num_blocks=200, block_size=4, max_batched_tokens=16, max_num_seqs=8, reserve_full=True),
    "no-buckets": EngineConfig(num_blocks=128, block_size=4, max_batched_tokens=16, max_num_seqs=8, bucket_slack=None),
}


@pytest.fixture(scope="module")
def cases(model64):
    out = []
    for seed in range(3):
        reqs = make_requests(seed)
        refs = {r.request_id: reference_generate(model64, r) for r in reqs}
        out.append((reqs, refs))
    return out


@pytest.mark.parametrize("name", PAGED_CONFIGS)
def test_paged_engines_match_reference(name, model64, cases):
    cfg = PAGED_CONFIGS[name]
    preemptions = 0
    for reqs, refs in cases:
        eng = Engine(model64, replace(cfg, check_writes=True))
        eng.logit_log = {}
        got = by_key(eng.run_offline(reqs))
        for r in reqs:
            toks, logs = refs[r.request_id]
            for i in range(r.n):
                assert got[(r.request_id, i)] == toks[i], f"{name}: request {r.request_id}.{i}"
                mine = torch.stack(eng.logit_log[(r.request_id, i)])
                torch.testing.assert_close(mine, torch.stack(logs[i]), atol=1e-10, rtol=0)
        assert eng.alloc.num_used == 0, "blocks leaked"
        assert all(rc == 0 for rc in eng.alloc.ref_count)
        eng.alloc.check_invariants()
        preemptions += eng.stats.preemptions
    if name.endswith("tight"):
        assert preemptions > 0, "config was meant to force preemption"
    if name == "reserve":
        assert preemptions == 0


def test_static_batching_matches_reference(model64, cases):
    for reqs, refs in cases:
        eng = StaticBatchEngine(model64, max_rows=7, max_model_len=128)
        eng.logit_log = {}
        got = by_key(eng.run_offline(reqs))
        for r in reqs:
            toks, logs = refs[r.request_id]
            for i in range(r.n):
                assert got[(r.request_id, i)] == toks[i], f"static: request {r.request_id}.{i}"
                mine = torch.stack(eng.logit_log[(r.request_id, i)])
                torch.testing.assert_close(mine, torch.stack(logs[i]), atol=1e-10, rtol=0)


@pytest.mark.parametrize("fork", [False, True])
def test_float32_logits_close_under_teacher_forcing(model32, fork):
    """In float32 compare logits along the engine's own token path, so a rare
    flipped sample cannot make the comparison diverge."""
    reqs = make_requests(7)
    eng = Engine(model32, EngineConfig(num_blocks=64, block_size=4, max_batched_tokens=16, max_num_seqs=9, fork=fork))
    eng.logit_log = {}
    comps = eng.run_offline(reqs)
    req = {r.request_id: r for r in reqs}
    with torch.no_grad():
        for c in comps:
            r = req[c.request_id]
            full = torch.tensor([r.prompt + c.tokens[:-1]])
            ref = model32(full)[0, len(r.prompt) - 1 :]
            mine = torch.stack(eng.logit_log[(c.request_id, c.index)])
            torch.testing.assert_close(mine, ref, atol=2e-5, rtol=1e-4)
