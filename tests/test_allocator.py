import random

import pytest

from fanout.block_manager import BlockAllocator, OutOfBlocks


def test_random_ops_keep_invariants_and_free_everything():
    rng = random.Random(0)
    a = BlockAllocator(32)
    owned: list[int] = []  # one entry per reference we hold
    for step in range(5000):
        op = rng.random()
        if op < 0.4 and a.num_free:
            owned.append(a.allocate())
        elif op < 0.6 and owned:
            b = rng.choice(owned)
            a.incref(b)
            owned.append(b)
        elif op < 0.9 and owned:
            a.decref(owned.pop(rng.randrange(len(owned))))
        elif owned:
            b = rng.choice(owned)
            a.register(b, hash(("content", b, step // 50)))
        if step % 97 == 0:
            a.check_invariants()
            assert a.num_used == len(set(owned))
            assert all(a.ref_count[b] == owned.count(b) for b in set(owned))
    for b in owned:
        a.decref(b)
    a.check_invariants()
    assert a.num_used == 0
    assert all(rc == 0 for rc in a.ref_count)


def test_double_free_is_caught():
    a = BlockAllocator(4)
    b = a.allocate()
    a.decref(b)
    with pytest.raises(AssertionError):
        a.decref(b)


def test_out_of_blocks():
    a = BlockAllocator(2)
    a.allocate(), a.allocate()
    with pytest.raises(OutOfBlocks):
        a.allocate()


def test_cached_block_is_revived_then_evicted_lru():
    a = BlockAllocator(3)
    b0, b1, b2 = a.allocate(), a.allocate(), a.allocate()
    a.register(b0, 100)
    a.register(b1, 101)
    a.decref(b0)
    a.decref(b1)
    assert a.num_free == 2 and a.is_evictable(b0)
    # revive b1: it leaves the evictable set
    assert a.lookup(101) == b1
    a.incref(b1)
    assert not a.is_evictable(b1) and a.num_free == 1
    # free list is empty, so the next allocation evicts b0 and forgets its hash
    assert a.allocate() == b0
    assert a.lookup(100) is None
    a.check_invariants()
    for b in (b0, b1, b2):
        a.decref(b)
    a.check_invariants()


def test_register_first_writer_wins():
    a = BlockAllocator(2)
    x, y = a.allocate(), a.allocate()
    a.register(x, 7)
    a.register(y, 7)
    assert a.lookup(7) == x
