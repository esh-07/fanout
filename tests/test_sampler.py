import torch

from fanout.sampler import sample


def _gens(seeds):
    return [torch.Generator().manual_seed(s) for s in seeds]


def test_row_does_not_depend_on_batch_companions():
    torch.manual_seed(0)
    logits = torch.randn(16, 257) * 3
    for seed in range(50):
        alone = sample(logits[3:4], [0.8], [0.9], _gens([seed]))[0]
        others = list(range(16))
        batch = sample(logits, [0.8] * 16, [0.9] * 16, _gens([seed if i == 3 else 999 + i for i in others]))
        assert batch[3] == alone


def test_greedy_and_tiny_top_p_pick_argmax():
    logits = torch.randn(8, 257)
    want = logits.argmax(-1).tolist()
    assert sample(logits, [0.0] * 8, [1.0] * 8, [None] * 8) == want
    assert sample(logits, [1.0] * 8, [1e-9] * 8, _gens(range(8))) == want


def test_top_p_never_samples_outside_nucleus():
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0] + [-10.0] * 253])
    probs = torch.softmax(logits[0], -1)
    nucleus = {0, 1}  # 0.64 + 0.24 = 0.88 >= 0.85
    assert probs[:2].sum() >= 0.85
    seen = {sample(logits, [1.0], [0.85], _gens([s]))[0] for s in range(400)}
    assert seen == nucleus


def test_empirical_distribution_matches_softmax():
    logits = torch.tensor([[1.0, 0.5, 0.0, -0.5]])
    probs = torch.softmax(logits[0], -1)
    n = 6000
    g = torch.Generator().manual_seed(0)
    counts = torch.zeros(4)
    for _ in range(n):
        counts[sample(logits, [1.0], [1.0], [g])[0]] += 1
    assert torch.allclose(counts / n, probs.float(), atol=0.02)


def test_one_uniform_per_token():
    g1, g2 = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    logits = torch.randn(1, 257)
    sample(logits, [1.0], [0.9], [g1])
    torch.rand((), generator=g2, dtype=torch.float64)
    assert torch.equal(g1.get_state(), g2.get_state())
