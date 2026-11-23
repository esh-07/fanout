"""Training text and benchmark prompts, taken from the local CPython stdlib source.

Nothing is bundled: the corpus is rebuilt from whatever interpreter runs the
scripts. Files are split into train/held-out by a hash of their path, so prompt
windows used in benchmarks come from files the model never trained on.
"""

from __future__ import annotations

import hashlib
import sysconfig
from pathlib import Path

import numpy as np

_SKIP_DIRS = {"test", "tests", "idlelib", "site-packages", "dist-packages", "lib2to3", "__pycache__"}


def _stdlib_files() -> list[Path]:
    root = Path(sysconfig.get_paths()["stdlib"])
    files = []
    for p in sorted(root.rglob("*.py")):
        if _SKIP_DIRS.intersection(p.relative_to(root).parts):
            continue
        files.append(p)
    return files


def _is_heldout(path: Path) -> bool:
    return hashlib.sha1(path.name.encode()).digest()[0] < 16  # ~6% of files


def load_split(split: str) -> np.ndarray:
    """All bytes of the split, files joined by newlines, as uint8."""
    want_heldout = split == "heldout"
    chunks = [p.read_bytes() for p in _stdlib_files() if _is_heldout(p) == want_heldout]
    return np.frombuffer(b"\n".join(chunks), dtype=np.uint8).copy()


def sample_prompts(lengths: list[int], seed: int) -> list[list[int]]:
    """Random windows of held-out stdlib source, one per requested length."""
    data = load_split("heldout")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(data) - max(lengths) - 1, size=len(lengths))
    return [data[s : s + n].tolist() for s, n in zip(starts, lengths)]
