"""Tests for the seeded TrainingSampler.

Defect risks mitigated:

* Non-determinism: the builder resumes builds from a task checkpoint
  that assumes the sampler's (time, crop) sequence is a pure function of
  the seed - a sampler that drifts would silently re-sample or skip
  regions after a restart.
* Out-of-range crops: crop starts beyond max_*_start would index outside
  the domain (silent wrap-around or IndexError deep in a worker).
* Degenerate configuration (max_crop_*_start <= 0) must fail loudly at
  draw time, not produce negative/garbage indices.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from training_data_builder.sampler import TrainingSampler


def _make(max_crop_x_start=10, max_crop_y_start=10, seed=0, **kw):
    return TrainingSampler(
        start_time=kw.pop("start_time", datetime(2000, 1, 1)),
        end_time=kw.pop("end_time", datetime(2000, 1, 2, 23)),
        max_crop_x_start=max_crop_x_start,
        max_crop_y_start=max_crop_y_start,
        seed=seed, **kw)


class TestDeterminism:
    def test_same_seed_same_sequence(self):
        """Oracle: two samplers with identical configuration must yield
        identical (time, x, y) triples, element for element."""
        a = [next(_make(seed=7)) for _ in range(20)]
        b = [next(_make(seed=7)) for _ in range(20)]
        assert a == b

    def test_different_seed_diverges(self):
        a = [next(_make(seed=0)) for _ in range(20)]
        b = [next(_make(seed=1)) for _ in range(20)]
        assert a != b

    def test_consumption_is_ordered_not_reset(self):
        """The sampler is a stateful stream: consecutive __next__ calls
        advance; accidentally re-seeding per call would produce the same
        sample forever (a real failure mode with rng-in-method bugs)."""
        s = _make(seed=0)
        first = next(s)
        second = next(s)
        assert first != second
        # and the stream is not exhausted-restarted
        third = next(s)
        assert third != first


class TestBounds:
    def test_times_within_window_and_hourly(self):
        """Every drawn time must be an hourly step inside
        [start_time, end_time] - the loader formats %H:00:00 and opens
        monthly files, so a non-hourly/out-of-window time fails far away
        from the sampler."""
        start, end = datetime(2020, 2, 1, 3), datetime(2020, 2, 2, 5)
        s = TrainingSampler(start_time=start, end_time=end,
                            max_crop_x_start=4, max_crop_y_start=4, seed=0)
        for _, i in zip(range(200), s):
            ts, x, y = i
            assert start <= ts <= end
            assert ts.minute == 0 and ts.second == 0

    def test_crops_within_bounds(self):
        """crop_x_start < max_crop_x_start (np.random.choice semantics:
        exclusive upper bound) - the builder passes W - patch_size, so a
        crop at the max would overrun the domain edge."""
        s = _make(max_crop_x_start=17, max_crop_y_start=9, seed=3)
        for _, i in zip(range(100), s):
            _, x, y = i
            assert 0 <= x < 17
            assert 0 <= y < 9

    def test_all_times_reachable(self):
        """Uniformity oracle (weak but cheap): over many draws every time
        step of a small window appears - a broken choice axis (e.g.
        off-by-one slicing) would starve the last hour."""
        start, end = datetime(2020, 2, 1, 0), datetime(2020, 2, 1, 5)
        s = TrainingSampler(start_time=start, end_time=end,
                            max_crop_x_start=4, max_crop_y_start=4, seed=0)
        seen = {next(s)[0] for _ in range(500)}
        expected = {datetime(2020, 2, 1, h) for h in range(6)}
        assert seen == expected


class TestFailurePaths:
    def test_zero_max_crop_raises(self):
        """np.random.choice(0) raises; pin the failure so a domain
        smaller than the patch size fails at the first draw with the
        sampler's own error, not a confusing downstream slice error."""
        s = _make(max_crop_x_start=0, max_crop_y_start=4)
        with pytest.raises(ValueError):
            next(s)

    def test_end_before_start_yields_no_times(self):
        """Boundary path: an empty time window must not hang or invent
        times - draws raise StopIteration-equivalents (choice on an
        empty list raises ValueError) on the first call."""
        s = TrainingSampler(
            start_time=datetime(2000, 1, 2),
            end_time=datetime(2000, 1, 1),
            max_crop_x_start=4, max_crop_y_start=4, seed=0)
        with pytest.raises((ValueError, IndexError)):
            next(s)
