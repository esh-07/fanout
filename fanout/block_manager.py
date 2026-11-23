"""Ref-counted KV block allocator with an optional content-addressed prefix cache.

Blocks are integers indexing into the cache tensors. A block with ref_count 0
is either on the free list or, if it holds a full block whose content hash is
registered, parked in an LRU of evictable blocks so a later sequence with the
same prefix can revive it without recomputing.
"""

from __future__ import annotations

from collections import OrderedDict


class OutOfBlocks(RuntimeError):
    pass


class BlockAllocator:
    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self.ref_count = [0] * num_blocks
        self._free = list(range(num_blocks - 1, -1, -1))  # pop() hands out low ids first
        self._hash_to_block: dict[int, int] = {}
        self._block_to_hash: dict[int, int] = {}
        self._evictable: OrderedDict[int, None] = OrderedDict()
        self.peak_used = 0
        # Slots of each block written so far; only maintained when the engine
        # runs with check_writes, but reset here so reuse starts clean.
        self.filled = [0] * num_blocks

    @property
    def num_free(self) -> int:
        """Blocks that can be handed out now (free or evictable)."""
        return len(self._free) + len(self._evictable)

    @property
    def num_used(self) -> int:
        return self.num_blocks - self.num_free

    def _touch_peak(self) -> None:
        used = self.num_used
        if used > self.peak_used:
            self.peak_used = used

    def allocate(self) -> int:
        if self._free:
            b = self._free.pop()
        elif self._evictable:
            b, _ = self._evictable.popitem(last=False)
            del self._hash_to_block[self._block_to_hash.pop(b)]
        else:
            raise OutOfBlocks
        self.ref_count[b] = 1
        self.filled[b] = 0
        self._touch_peak()
        return b

    def incref(self, b: int) -> None:
        if self.ref_count[b] == 0:
            del self._evictable[b]  # only cached blocks are revived; free-list blocks are never incref'd
        self.ref_count[b] += 1
        self._touch_peak()

    def decref(self, b: int) -> None:
        rc = self.ref_count[b] - 1
        if rc < 0:
            raise AssertionError(f"block {b} freed twice")
        self.ref_count[b] = rc
        if rc == 0:
            if b in self._block_to_hash:
                self._evictable[b] = None
            else:
                self._free.append(b)

    def register(self, b: int, content_hash: int) -> None:
        """Make a full block findable by its content hash. First writer wins."""
        if content_hash in self._hash_to_block or b in self._block_to_hash:
            return
        self._hash_to_block[content_hash] = b
        self._block_to_hash[b] = content_hash

    def lookup(self, content_hash: int) -> int | None:
        return self._hash_to_block.get(content_hash)

    def is_evictable(self, b: int) -> bool:
        return b in self._evictable

    def check_invariants(self) -> None:
        """Every block is in exactly one of: in use, free, evictable."""
        in_use = {b for b, rc in enumerate(self.ref_count) if rc > 0}
        free, evictable = set(self._free), set(self._evictable)
        assert len(free) == len(self._free), "duplicate entry in free list"
        assert not (in_use & free) and not (in_use & evictable) and not (free & evictable)
        assert len(in_use) + len(free) + len(evictable) == self.num_blocks
        assert set(self._block_to_hash) == set(self._hash_to_block.values())
