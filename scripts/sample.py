"""Print one group of completions for a held-out prompt, through the fork engine."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fanout.engine import Engine, EngineConfig  # noqa: E402
from fanout.model import load_model  # noqa: E402
from fanout.sequence import Request, SamplingParams  # noqa: E402

PROMPT = b'def _read_header(self, fp):\n    """Read the header'


def main() -> None:
    torch.set_num_threads(1)
    model = load_model(str(ROOT / "checkpoints" / "char-gpt.pt"))
    params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=120, ignore_eos=True)
    eng = Engine(model, EngineConfig(num_blocks=256, fork=True))
    comps = eng.run_offline([Request(0, list(PROMPT), params, seeds=[1, 2, 3])])
    for c in sorted(comps, key=lambda c: c.index):
        text = bytes(t for t in c.tokens if t < 256).decode("utf-8", "replace")
        print(f"--- seed {c.index + 1}\n{PROMPT.decode()}{text}\n")
    print(f"prompt tokens computed: {eng.stats.prompt_tokens_computed} (prompt is {len(PROMPT)}), "
          f"copy-on-write copies: {eng.stats.cow_copies}")


if __name__ == "__main__":
    main()
