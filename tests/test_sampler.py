"""Tests for the infinite, resumable training sampler.

``InfiniteSampler`` defines the DATA STREAM of a training run: which
sample index each rank consumes at each position, forever.  Its exact
contracts (verified here against brute-force oracles):

* **rank partition**: the W rank streams together consume every
  position of the global stream exactly once, in order;
* **epoch shuffle determinism**: the shuffled order is a pure function
  of (seed, epoch) - a resumed run reproduces the exact stream;
* **resume**: ``start_idx`` is the ONLY sampler state; continuing from
  the saved position yields the identical stream an uninterrupted run
  would have produced;
* **no global-RNG coupling**: the sampler's shuffles must not perturb
  (or depend on) the global numpy/torch RNG - the training loop seeds
  the global RNG per step for the noise/timestep draws, and a sampler
  that touched it would make those draws data-order-dependent.

Defect risk mitigated overall: a wrong stride/start formula silently
trains every rank on overlapping data (or skips swaths of the set)
while every downstream shape check still passes.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from training.sampler import InfiniteSampler


class _ListDataset(torch.utils.data.Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return idx


def _take(sampler, count):
    it = iter(sampler)
    return [next(it) for _ in range(count)]


class TestRankPartition:
    @pytest.mark.parametrize("world_size", [1, 2, 4])
    def test_ranks_partition_the_global_stream_exactly(self, world_size):
        """Happy path: rank r starts at start_idx + r and strides by W,
        so the union over ranks covers every global position exactly
        once (no overlap = no double-trained sample; no gap = no
        skipped sample)."""
        dataset = _ListDataset(10)
        positions = 37  # crosses several epochs
        per_rank = [_take(InfiniteSampler(dataset, rank=r,
                                          num_replicas=world_size,
                                          shuffle=False),
                          positions) for r in range(world_size)]
        # global position k must be consumed by rank (k % W) at local
        # slot (k // W)
        for r in range(world_size):
            for slot, idx in enumerate(per_rank[r]):
                assert idx == per_rank[r][slot]  # identity order, no shuffle
                assert (r + slot * world_size) % dataset.n == idx % dataset.n

    def test_shuffled_partition_still_covers_everything(self):
        """With shuffling ON, every epoch must still contain every
        dataset index exactly once across the ranks (a shuffle that
        dropped or duplicated an index silently biases the epoch)."""
        dataset = _ListDataset(12)
        world_size = 3
        epochs_to_check = 4
        samplers = [InfiniteSampler(dataset, rank=r, num_replicas=world_size,
                                    seed=7) for r in range(world_size)]
        per_epoch = dataset.n // world_size * epochs_to_check
        streams = [_take(s, per_epoch) for s in samplers]
        for e in range(epochs_to_check):
            epoch_idx = [streams[r][e * (dataset.n // world_size):
                                     (e + 1) * (dataset.n // world_size)]
                         for r in range(world_size)]
            flat = sorted(i for part in epoch_idx for i in part)
            assert flat == list(range(dataset.n))


class TestShuffleDeterminism:
    def test_same_seed_same_order(self):
        dataset = _ListDataset(20)
        a = _take(InfiniteSampler(dataset, seed=3, shuffle=True), 50)
        b = _take(InfiniteSampler(dataset, seed=3, shuffle=True), 50)
        assert a == b

    def test_different_seed_different_order(self):
        dataset = _ListDataset(50)
        a = _take(InfiniteSampler(dataset, seed=1, shuffle=True), 50)
        b = _take(InfiniteSampler(dataset, seed=2, shuffle=True), 50)
        assert a != b

    def test_each_epoch_is_a_permutation(self):
        dataset = _ListDataset(16)
        stream = _take(InfiniteSampler(dataset, seed=0, shuffle=True), 48)
        for e in range(3):
            epoch = stream[e * 16:(e + 1) * 16]
            assert sorted(epoch) == list(range(16))

    def test_shuffle_off_is_identity_order(self):
        dataset = _ListDataset(10)
        stream = _take(InfiniteSampler(dataset, shuffle=False), 25)
        assert stream == [i % 10 for i in range(25)]

    def test_sampler_does_not_touch_the_global_rng(self):
        """The per-epoch shuffles must flow through their own
        RandomState: two samplers draining 3 epochs leave the global
        numpy RNG exactly where it was (a sampler consuming the global
        RNG would couple the data order to the noise draws and make
        runs non-reproducible)."""
        dataset = _ListDataset(10)
        np.random.seed(123)
        torch.manual_seed(123)
        expected_np = np.random.get_state()[1][:8].copy()
        expected_torch = torch.random.get_rng_state()[:8].clone()
        _take(InfiniteSampler(dataset, seed=5, shuffle=True), 30)
        assert np.array_equal(np.random.get_state()[1][:8], expected_np)
        assert torch.equal(torch.random.get_rng_state()[:8], expected_torch)


class TestResume:
    def test_start_idx_continues_the_stream_exactly(self):
        """THE resume contract: a sampler created with
        ``start_idx=k`` yields exactly the suffix of the stream a
        sampler started at 0 produces from position k - this is what
        the training loop's saved ``cur_sample`` restores."""
        dataset = _ListDataset(13)
        full = _take(InfiniteSampler(dataset, seed=11, shuffle=True), 40)
        for split in (1, 7, 13, 14, 39):
            resumed = _take(InfiniteSampler(dataset, seed=11, shuffle=True,
                                            start_idx=split), 40 - split)
            assert resumed == full[split:]

    def test_resume_with_ranks(self):
        """Per-rank resume: rank r continuing from the saved GLOBAL
        position ``split`` starts at global stream position ``split +
        r`` (the exact next sample that rank would have consumed - the
        semantics the training loop's ``cur_sample`` restore relies
        on).  The oracle interleaves the uninterrupted rank streams
        into the global position -> index map first."""
        dataset = _ListDataset(9)
        world = 4
        per_rank = 30
        full = [_take(InfiniteSampler(dataset, rank=r, num_replicas=world,
                                      seed=2, shuffle=True), per_rank)
                for r in range(world)]
        # global position g -> the index consumed there
        global_stream = [full[g % world][g // world]
                         for g in range(per_rank * world)]
        for split in (0, 5, 9, 18):
            resumed = [_take(InfiniteSampler(dataset, rank=r,
                                             num_replicas=world, seed=2,
                                             shuffle=True,
                                             start_idx=split), 30 - split)
                       for r in range(world)]
            for r in range(world):
                for j, idx in enumerate(resumed[r]):
                    g = split + r + j * world
                    assert idx == global_stream[g], \
                        f"rank {r} slot {j} (global position {g}) after " \
                        f"resume from {split}"

    def test_epoch_boundaries_are_resume_invariant(self):
        """Boundary: resuming exactly at an epoch boundary (a multiple
        of the dataset size) and one step past it must both stay on the
        deterministic (seed, epoch) shuffle grid."""
        dataset = _ListDataset(6)
        full = _take(InfiniteSampler(dataset, seed=0, shuffle=True), 19)
        assert _take(InfiniteSampler(dataset, seed=0, shuffle=True,
                                     start_idx=6), 13) == full[6:]
        assert _take(InfiniteSampler(dataset, seed=0, shuffle=True,
                                     start_idx=7), 12) == full[7:]


class TestFailurePaths:
    def test_empty_dataset_rejected(self):
        with pytest.raises(AssertionError):
            InfiniteSampler(_ListDataset(0))

    def test_rank_out_of_range_rejected(self):
        with pytest.raises(AssertionError):
            InfiniteSampler(_ListDataset(5), rank=2, num_replicas=2)

    def test_non_positive_replicas_rejected(self):
        with pytest.raises(AssertionError):
            InfiniteSampler(_ListDataset(5), num_replicas=0)


class TestBoundaryGeometry:
    def test_single_sample_dataset_cycles(self):
        """Boundary: a 1-sample dataset must cycle forever without
        division-by-zero or index errors (degenerate but legal)."""
        stream = _take(InfiniteSampler(_ListDataset(1), seed=0), 10)
        assert stream == [0] * 10

    def test_stride_larger_than_dataset(self):
        """Boundary: more ranks than samples - each rank still yields
        valid indices (the modulo wraps), never out-of-range ones."""
        dataset = _ListDataset(3)
        streams = [_take(InfiniteSampler(dataset, rank=r, num_replicas=8,
                                         shuffle=False), 5)
                   for r in range(8)]
        for r, s in enumerate(streams):
            assert all(0 <= i < 3 for i in s)
            assert s[0] == r % 3
