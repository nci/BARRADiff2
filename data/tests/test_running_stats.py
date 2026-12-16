"""Unit tests for the running statistics of the built training set.

The builder folds every accepted sample into per-channel running
statistics (``<output-root>/stats/<var>_inp.pt`` / ``<var>_tgt.pt``).
Downstream training normalises the latents with these numbers, so they
carry the same correctness weight as the latents themselves: a wrong
mean/std silently mis-scales every training step - there is no visible
failure, the model just trains worse.

The original template implemented this with
``torch.nn.BatchNorm2d(z_channels, affine=False, track_running_stats=True)``
whose running buffers are NOT the dataset statistics: default
``momentum=0.1`` is an exponentially-decayed average of recent batches
seeded with (mean 0, var 1), and even the cumulative mode
(``momentum=None``) averages *per-batch* variances, excluding the
between-sample variance.  ``RunningStats`` replaces it with an exact
pooled Welford accumulator.  Every test below pins a property the
BatchNorm version measurably violates, plus the save/load/rebuild
contract the driver's resume logic relies on.
"""

from __future__ import annotations

import itertools
import json
import logging
import os

import numpy as np
import pytest
import torch
import zarr

from helpers import pooled_channel_moments
from training_data_builder.build_training_set import (
    RunningStats, init_schema, load_running_stats,
    merge_running_stats, rebuild_running_stats_from_store,
    save_running_stats,
)


def _assert_matches_oracle(stats, array, rtol=1e-9, atol=1e-9):
    """Assert ``stats`` equals the float64 pooled numpy oracle of
    ``array`` (N, C, h, w) and has tracked exactly N samples."""
    mean, var = pooled_channel_moments(array)
    np.testing.assert_allclose(stats.running_mean.numpy(), mean,
                                rtol=rtol, atol=atol)
    np.testing.assert_allclose(stats.running_var.numpy(), var,
                                rtol=rtol, atol=atol)
    assert int(stats.num_batches_tracked.item()) == len(array)


def _samples(n=7, channels=6, h=4, w=4, seed=42):
    """Synthetic latent-like samples with strongly drifting per-sample
    means (the between-sample variance is what a per-batch-variance
    accumulator - i.e. BatchNorm - silently drops)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        base = (100.0 + 37.0 * i) * np.ones((channels, 1, 1), np.float32)
        scale = (0.5 + 2.0 * np.arange(channels))[:, None, None]
        out.append((base + scale * rng.standard_normal(
            (channels, h, w))).astype(np.float32))
    return out


# ---------------------------------------------------------------------------
# Accumulation semantics (the property the BatchNorm version violates)
# ---------------------------------------------------------------------------


class TestAccumulation:
    def test_pooled_moments_match_numpy_oracle(self, tmp_path):
        """Defect risk: the stats must be THE dataset statistics - the
        pooled per-channel mean/variance over every value of every
        sample.  The template's BatchNorm with default momentum=0.1 is
        an EMA seeded with (0, 1) (after 10 samples 35% of its "mean" is
        still the init value), and BatchNorm's cumulative mode averages
        per-batch variances, excluding the between-sample variance that
        these drifting-mean samples deliberately carry.  Only the exact
        pooled oracle (rtol 1e-9) accepts a correct accumulator."""
        samples = _samples()
        stats = RunningStats(len(samples[0]))
        for i, x in enumerate(samples):
            stats.update(x)
            # incremental oracle, every step of the way (an EMA fails
            # this from the very first sample: 0.1*m + 0.9*0 != m)
            _assert_matches_oracle(stats, np.stack(samples[:i + 1]))

    def test_chunking_and_order_independence(self):
        """Defect risk: the driver folds one sample per accepted task,
        but the rebuild path replays rows one at a time and tests may
        batch - a chunking- or order-dependent merge (wrong n/k
        bookkeeping) would give different stats for the same data
        depending on the write path.  Welford's parallel merge must be
        exact for any chunking and any order."""
        samples = _samples()
        per_sample = RunningStats(6)
        for x in samples:
            per_sample.update(x)                      # (C, h, w) feeds
        batched = RunningStats(6)
        batched.update(np.stack(samples))            # one (N, C, h, w) feed
        shuffled = RunningStats(6)
        for x in reversed(samples):
            shuffled.update(x[None])                 # (1, C, h, w), reversed

        for other in (batched, shuffled):
            # bitwise equality across orders is not required (nor
            # possible): float64 rounding differs in the last ulp; the
            # pooled moments themselves must agree to ~1e-12
            torch.testing.assert_close(other.running_mean,
                                       per_sample.running_mean,
                                       rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(other.running_var,
                                       per_sample.running_var,
                                       rtol=1e-12, atol=1e-12)
        assert int(batched.num_batches_tracked.item()) == len(samples)

    def test_float32_latents_upcast_exactly(self):
        """Defect risk: the stored latents are float32; the accumulator
        must upcast before summing (float32 accumulation over 10^4+
        values loses ~1e-3 relative - silently wrong stats at exactly
        the precision downstream normalisation cares about)."""
        samples = _samples(n=9, h=8, w=8)
        stats = RunningStats(6)
        for x in samples:
            stats.update(x)
        _assert_matches_oracle(stats, np.stack(samples), rtol=1e-10,
                               atol=1e-10)
        # float64 input must be accepted identically
        stats64 = RunningStats(6)
        for x in samples:
            stats64.update(x.astype(np.float64))
        _assert_matches_oracle(stats64, np.stack(samples), rtol=1e-10,
                               atol=1e-10)

    def test_constant_and_single_value_channels(self):
        """Boundary path: orog/sftlf are *static* fields - their latent
        channels can be constant or single-valued, where ddof=1
        variance is 0/0.  A NaN or negative variance would poison every
        downstream sqrt/std; the boundary must be defined as exactly 0.
        A two-value channel must give the exact two-value variance."""
        stats = RunningStats(3)
        stats.update(np.full((3, 5, 5), 2.5, np.float32))    # constant
        assert float(stats.running_var.max()) == 0.0
        assert torch.isfinite(stats.running_std).all()
        assert float(stats.running_std.max()) == 0.0
        extra = np.full((2, 3, 1, 1), 2.5, np.float32)       # two more
        extra[0, 0] = 1.0                                    # values in
        extra[1, 0] = 3.0                                    # channel 0 only
        stats.update(extra)
        # channel 0 now has values {2.5 x25, 1.0, 3.0}: exact variance
        vals = np.array([2.5] * 25 + [1.0, 3.0])
        np.testing.assert_allclose(stats.running_var[0].item(),
                                   vals.var(ddof=1), rtol=1e-12)
        # channels 1, 2 are still constant
        assert float(stats.running_var[1]) == 0.0
        assert float(stats.running_var[2]) == 0.0

    def test_running_std_is_sqrt_of_variance(self):
        stats = RunningStats(4)
        for x in _samples(n=3, channels=4):
            stats.update(x)
        np.testing.assert_allclose(
            stats.running_std.numpy(), stats.running_var.sqrt().numpy(),
            rtol=1e-15)


# ---------------------------------------------------------------------------
# Validation (failure paths must be loud, never silently mis-averaged)
# ---------------------------------------------------------------------------


class TestValidation:
    def test_rejects_raw_5d_worker_payload(self):
        """Defect risk: the worker payloads are 5D (N, C, 1, H, W) and
        the template fed its BatchNorm directly from the payload dict;
        a silent squeeze/reshape of the wrong axis would average over
        the channel axis or the frame axis and produce confidently
        wrong stats.  The exact reference call shape must raise with
        guidance to squeeze at the call site."""
        payload = np.ones((1, 192, 1, 16, 16), np.float32)
        with pytest.raises(ValueError, match=r"\(N, C, 1, H, W\)"):
            RunningStats(192).update(payload)

    def test_rejects_wrong_channel_count(self):
        """Defect risk: input latents have 192 channels and target
        latents 64; the template used ONE z_channels for both sides.  A
        64-channel accumulator fed the input (or vice versa) must fail
        loudly - a silent broadcast would misalign every channel's
        stats (channel 64's mean reported as channel 0's)."""
        with pytest.raises(ValueError, match="192 channels, expected 64"):
            RunningStats(64).update(np.ones((192, 4, 4), np.float32))
        with pytest.raises(ValueError, match="64 channels, expected 192"):
            RunningStats(192).update(np.ones((64, 4, 4), np.float32))

    def test_rejects_non_finite_values(self):
        """Defect risk: the driver only feeds NaN-checked samples, but
        the rebuild path reads zarr rows whose *unwritten* slots are
        NaN-filled; one NaN value folded in poisons the mean and
        variance of its channel (NaN propagates through every later
        merge)."""
        for bad in (np.full((3, 2, 2), np.nan, np.float32),
                    np.full((3, 2, 2), np.inf, np.float32)):
            with pytest.raises(ValueError, match="non-finite"):
                RunningStats(3).update(bad)

    def test_rejects_non_floating_dtype(self):
        """Defect risk: an integer latent array means a plumbing bug
        upstream (a grey image or an index array reaching the stats
        site); averaging it silently would mask the bug with plausible
        numbers."""
        with pytest.raises(TypeError, match="floating dtype"):
            RunningStats(3).update(np.ones((3, 2, 2), np.int32))

    def test_rejects_empty_sample_and_bad_constructor(self):
        stats = RunningStats(3)
        with pytest.raises(ValueError, match="empty"):
            stats.update(np.zeros((3, 0, 0), np.float32))
        with pytest.raises(ValueError, match="positive"):
            RunningStats(0)


# ---------------------------------------------------------------------------
# Persistence (the resume contract)
# ---------------------------------------------------------------------------


class _WarningLogger:
    """Captures logger.warning calls (load_running_stats accepts any
    logger-like object)."""

    def __init__(self):
        self.warnings = []

    def warning(self, msg):
        self.warnings.append(msg)


class TestSaveLoad:
    def test_resume_roundtrip_is_bitwise_exact(self, tmp_path):
        """Defect risk: resume must CONTINUE the pooled statistics, not
        restart or approximate them.  The state dict has to carry every
        accumulator buffer - a missing buffer (e.g. the value count)
        silently divides by a wrong n on resume.  Saving mid-stream,
        loading and continuing must be bit-identical to an uninterrupted
        run."""
        samples = _samples()
        path = str(tmp_path / "stats.pt")

        interrupted = RunningStats(6)
        for x in samples[:3]:
            interrupted.update(x)
        save_running_stats(interrupted, path)

        resumed = load_running_stats(path, 6)
        for x in samples[3:]:
            resumed.update(x)

        straight = RunningStats(6)
        for x in samples:
            straight.update(x)

        assert torch.equal(resumed.running_mean, straight.running_mean)
        assert torch.equal(resumed.running_var, straight.running_var)
        assert int(resumed.num_batches_tracked.item()) == len(samples)
        assert int(resumed.num_values_tracked.item()) == \
            int(straight.num_values_tracked.item())

    def test_save_is_atomic_and_leaves_no_tmp(self, tmp_path):
        """Defect risk: torch.save straight onto the destination leaves
        a *torn* pickle when the process dies mid-write and the next
        resume crashes in torch.load (the template wrote in place,
        twice per sample).  The tmp+os.replace write must leave exactly
        one file, and re-saving must replace the previous file."""
        path = str(tmp_path / "stats.pt")
        stats = RunningStats(6)
        stats.update(_samples(n=1)[0])
        save_running_stats(stats, path)
        save_running_stats(stats, path)          # overwrite in place
        assert os.listdir(tmp_path) == ["stats.pt"]
        assert load_running_stats(path, 6).num_batches_tracked.item() == 1

    def test_load_missing_file_returns_fresh(self, tmp_path):
        """Defect risk: a fresh output root has no stats file; the
        loader must return a zeroed accumulator (not raise), and the
        driver's reconciliation then keeps it consistent with the
        data."""
        stats = load_running_stats(str(tmp_path / "absent.pt"), 8)
        assert int(stats.num_batches_tracked.item()) == 0
        assert float(stats.running_mean.abs().max()) == 0.0

    def test_load_torn_file_self_heals_with_warning(self, tmp_path):
        """Defect risk: a crash mid-save leaves an unreadable pickle;
        bricking the resume (the template's behaviour) is worse than
        rebuilding, and silently ignoring it would hide the data loss.
        The loader must return a fresh accumulator and WARN - the
        driver's startup reconciliation then rebuilds it from the
        stored latents."""
        path = str(tmp_path / "stats.pt")
        with open(path, "wb") as fh:
            fh.write(b"not a torch archive: torn by a crash")
        logger = _WarningLogger()
        stats = load_running_stats(path, 8, logger=logger)
        assert int(stats.num_batches_tracked.item()) == 0
        assert len(logger.warnings) == 1
        assert "unreadable" in logger.warnings[0]

    def test_load_wrong_channel_count_raises(self, tmp_path):
        """Defect risk: a *loadable* state dict with the wrong channel
        count is a schema mismatch (e.g. 192-channel input stats opened
        as target stats); load_state_dict's strict size check must
        raise instead of silently misaligning channels."""
        path = str(tmp_path / "stats.pt")
        save_running_stats(RunningStats(192), path)
        with pytest.raises(RuntimeError, match="size mismatch"):
            load_running_stats(path, 64)

    def test_load_rejects_foreign_state_dict(self, tmp_path):
        """Defect risk: a state dict with missing/extra keys means the
        file format drifted (another tool, another version); strict
        loading must fail loudly rather than half-load."""
        path = str(tmp_path / "stats.pt")
        torch.save({"running_mean": torch.zeros(8, dtype=torch.float64)},
                    path)
        with pytest.raises(Exception):
            load_running_stats(path, 8)


# ---------------------------------------------------------------------------
# Merging accumulators (the sharded-entrypoint pooling primitive)
# ---------------------------------------------------------------------------


def _shard_samples(seed, n, offset=0.0, channels=6, h=4, w=4):
    """Latent-like samples of one *shard*: same drifting-mean structure
    as :func:`_samples` but drawn from a per-seed rng, plus an optional
    constant offset so different shards have visibly different pooled
    statistics (a merge that averaged shard means instead of pooling
    values must fail the oracle, not pass by coincidence)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        base = (100.0 + 37.0 * i + offset) * np.ones((channels, 1, 1),
                                                     np.float32)
        scale = (0.5 + 2.0 * np.arange(channels))[:, None, None]
        out.append((base + scale * rng.standard_normal(
            (channels, h, w))).astype(np.float32))
    return out


def _accumulate(samples, channels=None):
    stats = RunningStats(channels if channels is not None
                         else samples[0].shape[0])
    for x in samples:
        stats.update(x)
    return stats


class TestMerge:
    def test_merge_two_accumulators_matches_pooled_oracle(self):
        """Defect risk: the sharded entrypoint installs the merged state
        as THE running statistics of the whole training set, so the
        merge must produce the pooled per-channel mean / unbiased
        variance of the UNION of both shards' values - not the average
        of the shard means (wrong unless the shards are equal-sized)
        and not the average of the shard variances (drops the
        between-shart variance, exactly the BatchNorm defect measured
        in the module docstring, reincarnated at shard level).  Only
        the exact float64 pooled oracle accepts a correct merge."""
        a = _shard_samples(seed=11, n=4)
        b = _shard_samples(seed=23, n=5, offset=500.0)
        merged = _accumulate(a).merge(_accumulate(b))
        _assert_matches_oracle(merged, np.stack(a + b),
                               rtol=1e-12, atol=1e-12)
        # and it equals accumulating the union in ONE accumulator (the
        # identity the per-shard accumulation and the merge must share)
        straight = _accumulate(a + b)
        torch.testing.assert_close(merged.running_mean,
                                   straight.running_mean,
                                   rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(merged.running_var,
                                   straight.running_var,
                                   rtol=1e-12, atol=1e-12)
        assert int(merged.num_batches_tracked.item()) == 9

    def test_merge_is_order_independent_and_associative(self):
        """Defect risk: the entrypoint feeds shards in --seed-list
        order; a merge whose result depended on that order (asymmetric
        or non-associative bookkeeping of n/m2) would make the training
        set's statistics depend on an arbitrary CLI choice.  Every
        order and every grouping of three shards must give the same
        moments, all equal to the pooled oracle."""
        shards = [_shard_samples(seed=s, n=k, offset=100.0 * s)
                  for s, k in ((3, 2), (7, 4), (11, 3))]
        accs = [_accumulate(s) for s in shards]

        results = []
        for perm in itertools.permutations(range(3)):
            a, b, c = (accs[i] for i in perm)
            results.append(a.merge(b).merge(c))       # every order
            results.append(a.merge(b.merge(c)))       # both groupings
        oracle = _accumulate(shards[0] + shards[1] + shards[2])
        for merged in results:
            torch.testing.assert_close(merged.running_mean,
                                       oracle.running_mean,
                                       rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(merged.running_var,
                                       oracle.running_var,
                                       rtol=1e-12, atol=1e-12)
            assert int(merged.num_batches_tracked.item()) == 9

    def test_merge_with_empty_operand_is_identity(self):
        """Boundary path: a fresh (zeroed) accumulator must merge as a
        no-op in both directions.  Defect risk: merge_running_stats
        starts its reduction from a fresh accumulator, and a shard's
        first merge is therefore empty-with-full; a formula that
        divides by the operand's n (instead of the pooled total) or
        fails to zero the m2 of an empty state would corrupt every
        merged result."""
        full = _accumulate(_shard_samples(seed=5, n=3))
        empty = RunningStats(6)

        for merged in (empty.merge(full), full.merge(empty)):
            torch.testing.assert_close(merged.running_mean,
                                       full.running_mean,
                                       rtol=1e-15, atol=1e-15)
            torch.testing.assert_close(merged.running_var,
                                       full.running_var,
                                       rtol=1e-15, atol=1e-15)
            assert int(merged.num_batches_tracked.item()) == 3
            assert int(merged.num_values_tracked.item()) == \
                int(full.num_values_tracked.item())

    def test_merge_two_empty_accumulators_yields_fresh(self):
        """Boundary path: two empty operands pool zero values - the
        degenerate case of the merge formula's n_a+n_b denominators.  A
        naive implementation divides 0/0 and yields NaN buffers, which
        would then poison every downstream merge; the result must be a
        clean zeroed accumulator."""
        merged = RunningStats(6).merge(RunningStats(6))
        assert int(merged.num_batches_tracked.item()) == 0
        assert int(merged.num_values_tracked.item()) == 0
        assert float(merged.running_mean.abs().max()) == 0.0
        assert float(merged.running_var.abs().max()) == 0.0
        assert torch.isfinite(merged.running_mean).all()
        assert torch.isfinite(merged.running_var).all()

    def test_merge_unequal_shards_weight_by_value_count(self):
        """Boundary path: shards of very different sizes (1 vs 6
        samples) must weight each shard by its VALUE count.  Defect
        risk: a merge of per-shard *means* (or an n/k bookkeeping slip
        that swaps values for batches when the h*w differ) gives the
        equal-weight average (295.8 on these drifting-mean samples)
        instead of the pooled mean (436.0) - plausible, silently wrong,
        and only separable from the truth with unequal sizes."""
        small = _shard_samples(seed=1, n=1)
        big = _shard_samples(seed=2, n=6, offset=300.0)
        merged = _accumulate(small).merge(_accumulate(big))
        _assert_matches_oracle(merged, np.stack(small + big),
                               rtol=1e-12, atol=1e-12)
        # the wrong equal-weight average must be measurably different
        # (measured on these samples: 436.0 pooled vs 295.8 averaged)
        wrong = 0.5 * (_accumulate(small).running_mean
                       + _accumulate(big).running_mean)
        assert not torch.allclose(merged.running_mean, wrong, rtol=1e-3)
        assert int(merged.num_batches_tracked.item()) == 7

    def test_merge_single_value_operands_two_value_variance(self):
        """Boundary path: operands with ONE value per channel (1x1x1
        samples, variance defined 0) must pool to the exact two-value
        variance - the smallest non-degenerate merge, pinning the
        m2 = var*(n-1) <-> var = m2/(n-1) round trip at n=1 where a
        max(n-1, 0) slip silently negates the whole merge term."""
        a = RunningStats(3)
        a.update(np.full((3, 1, 1), 3.0, np.float32))
        b = RunningStats(3)
        b.update(np.full((3, 1, 1), 7.0, np.float32))
        merged = a.merge(b)
        np.testing.assert_allclose(merged.running_mean.numpy(),
                                   np.full(3, 5.0), rtol=1e-15)
        np.testing.assert_allclose(merged.running_var.numpy(),
                                   np.full(3, 8.0), rtol=1e-12,
                                   atol=1e-12)   # var({3,7}, ddof=1) = 8

    def test_merge_does_not_mutate_operands(self):
        """Defect risk: an in-place merge would corrupt the caller's
        accumulators - the shard merger loads per-shard states once and
        the API must keep them reusable (e.g. merging the same shard
        list into two different output dirs must give identical
        results)."""
        a = _accumulate(_shard_samples(seed=3, n=2))
        b = _accumulate(_shard_samples(seed=4, n=3, offset=90.0))
        mean_a, var_a = a.running_mean.clone(), a.running_var.clone()
        mean_b, var_b = b.running_mean.clone(), b.running_var.clone()
        first = a.merge(b)
        second = a.merge(b)
        assert first is not a and first is not b
        torch.testing.assert_close(first.running_mean,
                                   second.running_mean,
                                   rtol=0, atol=0)   # bit-identical
        torch.testing.assert_close(a.running_mean, mean_a, rtol=0, atol=0)
        torch.testing.assert_close(a.running_var, var_a, rtol=0, atol=0)
        torch.testing.assert_close(b.running_mean, mean_b, rtol=0, atol=0)
        torch.testing.assert_close(b.running_var, var_b, rtol=0, atol=0)

    def test_merge_channel_count_mismatch_raises(self):
        """Defect risk: input stats have 192 channels and target stats
        64; a merge that broadcast one into the other (instead of
        failing) would misalign every channel's pooled statistic - the
        same silent corruption load_running_stats' size check exists
        to prevent, now needed at the merge site too."""
        with pytest.raises(ValueError, match="64 channels into 192"):
            RunningStats(192).merge(RunningStats(64))
        with pytest.raises(ValueError, match="192 channels into 64"):
            RunningStats(64).merge(RunningStats(192))

    def test_merge_non_finite_operand_raises(self):
        """Defect risk: a loadable-but-corrupt state dict (NaN hand
        -injected, or a torn file that still unpickles) must never
        enter a merge: NaN propagates through every later merge and
        every downstream normalisation, and the pooled stats would
        silently become NaN for the whole dataset."""
        poisoned = _accumulate(_shard_samples(seed=9, n=2))
        poisoned.running_mean[1] = float("nan")
        clean = _accumulate(_shard_samples(seed=10, n=2))
        with pytest.raises(ValueError, match="non-finite"):
            poisoned.merge(clean)
        with pytest.raises(ValueError, match="non-finite"):
            clean.merge(poisoned)

    def test_merged_state_roundtrips_through_save_load(self, tmp_path):
        """Defect risk: the merged accumulators are what downstream
        training consumes; they must persist and reload through the
        same state-dict contract as the per-shard stats (a buffer the
        merge forgets to carry - e.g. the value count - would divide by
        the wrong n on any later resume-style use)."""
        a = _accumulate(_shard_samples(seed=1, n=3))
        b = _accumulate(_shard_samples(seed=2, n=4, offset=40.0))
        merged = a.merge(b)
        path = str(tmp_path / "merged.pt")
        save_running_stats(merged, path)
        reloaded = load_running_stats(path, 6)
        torch.testing.assert_close(reloaded.running_mean,
                                   merged.running_mean, rtol=0, atol=0)
        torch.testing.assert_close(reloaded.running_var,
                                   merged.running_var, rtol=0, atol=0)
        assert int(reloaded.num_batches_tracked.item()) == 7
        assert int(reloaded.num_values_tracked.item()) == \
            int(merged.num_values_tracked.item())


class TestMergeRunningStatsFunction:
    def test_reduces_a_shard_list_to_the_pooled_oracle(self):
        """Happy path of the entrypoint's actual call shape: a list of
        per-shard accumulators (built independently, like the per-seed
        builder runs) reduces to the pooled statistics of the union."""
        shard_sets = [_shard_samples(seed=s, n=k, offset=75.0 * s)
                      for s, k in ((0, 3), (100, 2), (7, 5))]
        merged = merge_running_stats([_accumulate(s) for s in shard_sets])
        _assert_matches_oracle(
            merged, np.concatenate([np.stack(s) for s in shard_sets]),
            rtol=1e-12, atol=1e-12)

    def test_single_accumulator_list_returns_equivalent_fresh_state(self):
        """Boundary path: one shard (a --seed-list of one seed) must
        merge to a state equal to that shard's own stats, and the
        result must be a FRESH object - returning the input by
        reference would alias the caller's accumulator."""
        samples = _shard_samples(seed=42, n=3)
        only = _accumulate(samples)
        merged = merge_running_stats([only])
        assert merged is not only
        _assert_matches_oracle(merged, np.stack(samples),
                               rtol=1e-12, atol=1e-12)

    def test_empty_list_raises(self):
        """Failure path: merging nothing is a caller bug (the
        entrypoint validates >= 1 shard seed); quietly returning a
        zeroed accumulator would install stats describing ZERO samples
        as the statistics of a non-empty training set."""
        with pytest.raises(ValueError, match="at least one accumulator"):
            merge_running_stats([])

    def test_channel_mismatch_inside_the_list_raises(self):
        """Failure path: a list mixing 192-channel and 64-channel
        accumulators (input and target stats swapped or misloaded) must
        fail loudly at the first cross-channel merge."""
        with pytest.raises(ValueError, match="channels"):
            merge_running_stats([RunningStats(192), RunningStats(64)])


# ---------------------------------------------------------------------------
# Rebuild from the zarr store (the reconciliation path)
# ---------------------------------------------------------------------------


def _make_store(tmp_path, rows, num_samples=4, input_ch=5, target_ch=3,
                torn_pair_at=None, corrupt_at=None):
    """A store like the driver's: init_schema + hand-written rows.
    ``rows`` maps idx -> (input, target) arrays; unwritten slots stay
    NaN-filled.  ``torn_pair_at`` writes only the input side (a crash
    between the two zarr writes); ``corrupt_at`` writes a row mixing
    NaN and finite values."""
    path = str(tmp_path / "store.zarr")
    init_schema(path, num_samples, input_ch, target_ch, 4, 4)
    with zarr.open(path, "a") as ds:
        for idx, (row_in, row_tgt) in rows.items():
            ds["input"][idx] = row_in
            if idx != torn_pair_at:
                ds["target"][idx] = row_tgt
        if corrupt_at is not None:
            bad = np.zeros((input_ch, 4, 4), np.float32)
            bad[0, 0, 0] = np.nan
            ds["input"][corrupt_at] = bad
    return path


class TestRebuildFromStore:
    def _rows(self, n=3, input_ch=5, target_ch=3, seed=7):
        rng = np.random.default_rng(seed)
        rows = {}
        for i in range(n):
            rows[i] = (rng.standard_normal((input_ch, 4, 4)).astype(
                np.float32) + i,
                rng.standard_normal((target_ch, 4, 4)).astype(np.float32))
        return rows

    def test_rebuild_matches_oracle_over_written_rows(self, tmp_path):
        """Defect risk: the rebuild is what heals torn/stale/missing
        stats files; it must skip the NaN-filled *unwritten* slots
        (averaging them poisons every channel) and reproduce the pooled
        oracle over exactly the written rows."""
        rows = self._rows(n=3)
        path = _make_store(tmp_path, rows, num_samples=4)
        input_stats, target_stats = RunningStats(5), RunningStats(3)
        input_stats.update(np.ones((5, 2, 2), np.float32))   # stale state
        written = rebuild_running_stats_from_store(path, input_stats,
                                                   target_stats)
        assert written == [0, 1, 2]
        _assert_matches_oracle(input_stats,
                               np.stack([rows[i][0] for i in written]))
        _assert_matches_oracle(target_stats,
                               np.stack([rows[i][1] for i in written]))

    def test_rebuild_torn_pair_counts_as_unwritten(self, tmp_path):
        """Defect risk: a crash between the input and the target zarr
        write leaves one finite side; averaging such a half-sample would
        describe data that does not exist.  It must be skipped (the task
        is not checkpointed and re-runs on resume), and its index must
        not be reported as written."""
        rows = self._rows(n=3)
        path = _make_store(tmp_path, rows, num_samples=4, torn_pair_at=1)
        input_stats, target_stats = RunningStats(5), RunningStats(3)
        written = rebuild_running_stats_from_store(path, input_stats,
                                                   target_stats)
        assert written == [0, 2]
        _assert_matches_oracle(input_stats,
                               np.stack([rows[i][0] for i in written]))

    def test_rebuild_raises_on_partially_written_row(self, tmp_path):
        """Defect risk: written rows are NaN-checked *before* they are
        stored, so a row mixing NaN and finite values means the store
        itself is corrupt; averaging it silently would hide data
        corruption behind plausible statistics."""
        rows = self._rows(n=2)
        path = _make_store(tmp_path, rows, num_samples=3, corrupt_at=1)
        with pytest.raises(RuntimeError, match="partially written"):
            rebuild_running_stats_from_store(path, RunningStats(5),
                                             RunningStats(3))

    def test_rebuild_resets_previous_accumulator_state(self, tmp_path):
        """Defect risk: a rebuild that *merges* into existing state
        double-counts every row - precisely the divergence the
        reconciliation exists to heal; the accumulator must start from
        zero whatever it held before."""
        rows = self._rows(n=2)
        path = _make_store(tmp_path, rows, num_samples=2)
        input_stats, target_stats = RunningStats(5), RunningStats(3)
        # stale state from some unrelated data (obviously different
        # magnitudes, so inequality is not an accident)
        input_stats.update(np.full((5, 4, 4), 1000.0, np.float32))
        target_stats.update(np.full((3, 4, 4), -1000.0, np.float32))
        before_mean = input_stats.running_mean.clone()
        rebuild_running_stats_from_store(path, input_stats, target_stats)
        _assert_matches_oracle(input_stats,
                               np.stack([r[0] for r in rows.values()]))
        _assert_matches_oracle(target_stats,
                               np.stack([r[1] for r in rows.values()]))
        assert not torch.allclose(input_stats.running_mean, before_mean)
