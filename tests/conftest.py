import random

import pytest
import torch

from fanout.model import GPT, ModelConfig
from fanout.sequence import Request, SamplingParams

torch.set_num_threads(1)


@pytest.fixture(scope="session")
def model64() -> GPT:
    torch.manual_seed(0)
    return GPT(ModelConfig(d_model=64, n_layer=2, n_head=4)).double().eval()


@pytest.fixture(scope="session")
def model32() -> GPT:
    torch.manual_seed(1)
    return GPT(ModelConfig(d_model=64, n_layer=2, n_head=4)).eval()


def make_requests(seed: int, n_req: int = 6, group: int = 3, max_prompt: int = 40, max_new: int = 30) -> list[Request]:
    rng = random.Random(seed)
    reqs = []
    for r in range(n_req):
        params = SamplingParams(
            temperature=rng.choice([0.0, 0.7, 1.0]), top_p=rng.choice([1.0, 0.9]), max_tokens=max_new, ignore_eos=True
        )
        reqs.append(
            Request(
                request_id=r,
                prompt=[rng.randrange(256) for _ in range(rng.randint(1, max_prompt))],
                params=params,
                seeds=[seed * 1000 + r * 10 + i for i in range(group)],
                stop_lengths=[rng.randint(1, max_new) for _ in range(group)],
            )
        )
    return reqs


def by_key(completions) -> dict:
    return {(c.request_id, c.index): c.tokens for c in completions}
