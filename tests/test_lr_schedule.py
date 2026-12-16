"""Tests for the warmup-stable-decay learning-rate schedule.

The schedule is a pure function of the step counter - that purity is
what makes a resumed run land on exactly the learning rate it would
have computed without the interruption, so the tests pin the exact
analytic shape at every phase boundary (the off-by-one class of bug:
warmup that never reaches the peak, a decay that starts one step early
or never reaches ~0, an empty stable phase that silently clips).

Defect risks mitigated:

* **warmup shape**: a wrong endpoint formula (``step / warmup`` vs
  ``(step + 1) / warmup``) silently trains the first steps at ~0 lr or
  overshoots the peak; pinned by exact values at steps 0, warmup-1 and
  the first stable step.
* **decay shape**: half-cosine must start at the peak and end at ~0 at
  the LAST step; a decay window off by one trains the final steps at a
  nonzero lr (measurably worse converged models) or clips the schedule.
* **default decay window** (None = final 10%): a drift of the default
  changes every experiment that relied on it.
* **failure paths**: inconsistent schedules must raise, never clip.
"""

from __future__ import annotations

import math

import pytest

from training.training_loop import learning_rate_schedule


class TestWarmupPhase:
    def test_warmup_starts_nonzero_and_hits_peak_exactly(self):
        """Linear warmup: step 0 trains at base_lr/warmup (never 0 - a
        zero first step wastes data and breaks gradient-based
        diagnostics), and the last warmup step already trains at the
        full peak."""
        base, total = 1e-3, 100
        assert learning_rate_schedule(0, total, base,
                                      warmup_steps=10) == pytest.approx(base / 10)
        assert learning_rate_schedule(9, total, base,
                                      warmup_steps=10) == pytest.approx(base)
        # first stable step: exactly the peak, no overshoot
        assert learning_rate_schedule(10, total, base,
                                      warmup_steps=10) == pytest.approx(base)

    def test_warmup_is_linear(self):
        base, total = 1.0, 100
        values = [learning_rate_schedule(s, total, base, warmup_steps=4)
                  for s in range(4)]
        assert values == pytest.approx([0.25, 0.5, 0.75, 1.0])

    def test_zero_warmup_starts_at_the_peak(self):
        """Boundary: warmup_steps=0 disables warmup; step 0 trains at
        the peak (the documented no-warmup contract)."""
        assert learning_rate_schedule(0, 100, 1e-3,
                                      warmup_steps=0) == pytest.approx(1e-3)


class TestStablePhase:
    def test_stable_phase_is_exactly_base_lr(self):
        base = 5e-4
        for step in range(5, 95):
            assert learning_rate_schedule(step, 100, base,
                                          warmup_steps=5,
                                          decay_steps=5) == pytest.approx(base)


class TestDecayPhase:
    def test_half_cosine_decay_shape(self):
        """The decay is base_lr * (1 + cos(pi * progress)) / 2: the
        peak at its first step, exactly half the peak at the middle of
        the window, and ~0 at the final step of the run."""
        base, total, decay = 1e-3, 100, 20
        decay_start = total - decay
        assert learning_rate_schedule(decay_start, total, base,
                                      decay_steps=decay) == pytest.approx(base)
        mid = decay_start + decay // 2
        assert learning_rate_schedule(mid, total, base,
                                      decay_steps=decay) == pytest.approx(base / 2)
        last = learning_rate_schedule(total - 1, total, base, decay_steps=decay)
        expected = base * 0.5 * (1 + math.cos(math.pi * (decay - 1) / decay))
        assert last == pytest.approx(expected)
        assert last < base * 0.01  # effectively annealed to zero

    def test_every_decay_value_matches_the_closed_form(self):
        base, total, decay = 2.0, 50, 10
        decay_start = total - decay
        for step in range(decay_start, total):
            progress = (step - decay_start) / decay
            expected = base * 0.5 * (1 + math.cos(math.pi * progress))
            assert learning_rate_schedule(step, total, base,
                                          decay_steps=decay) == pytest.approx(expected)

    def test_default_decay_window_is_final_ten_percent(self):
        """decay_steps=None must keep its documented meaning: the final
        10% of the run (pinned exactly - the default silently shapes
        every experiment that omits the setting)."""
        total, base = 100, 1.0
        assert learning_rate_schedule(89, total, base) == pytest.approx(base)
        assert learning_rate_schedule(90, total, base) == pytest.approx(base)
        assert learning_rate_schedule(99, total, base) < base

    def test_single_step_decay_window(self):
        """Boundary: the schedule is the continuous decay curve
        ``lr(t) = base * (1 + cos(pi*(t-start)/D)) / 2`` SAMPLED at
        integer steps, and training ends at step total-1 - so a one-step
        window (D=1) samples only the curve's start: the peak.  It is
        degenerate but coherent (never a division by zero, never an
        out-of-window extrapolation)."""
        assert learning_rate_schedule(9, 10, 1.0,
                                      decay_steps=1) == pytest.approx(1.0)


class TestPurityAndResume:
    def test_pure_function_of_step(self):
        """Two calls with the same arguments must agree (no hidden
        state) - the resume contract rests on it."""
        for step in (0, 7, 50, 99):
            a = learning_rate_schedule(step, 100, 1e-3, warmup_steps=10,
                                       decay_steps=20)
            b = learning_rate_schedule(step, 100, 1e-3, warmup_steps=10,
                                       decay_steps=20)
            assert a == b

    def test_progress_clamped_inside_the_decay_window(self):
        """Boundary: the sampled curve never extrapolates - the cosine
        is clamped to the window.  A step PAST the run's end (a caller
        bug, e.g. an off-by-one in a custom loop) must not swing back UP
        the cosine curve; it clamps to the curve's end value of 0."""
        base, total, decay = 1.0, 10, 5
        assert learning_rate_schedule(total - 1, total, base,
                                      decay_steps=decay) == pytest.approx(
            base * 0.5 * (1 + math.cos(math.pi * (decay - 1) / decay)))
        assert learning_rate_schedule(total, total, base,
                                      decay_steps=decay) == pytest.approx(0.0)
        assert learning_rate_schedule(total + 5, total, base,
                                      decay_steps=decay) == pytest.approx(0.0)


class TestFailures:
    def test_non_positive_total_rejected(self):
        with pytest.raises(ValueError, match="total_training_steps"):
            learning_rate_schedule(0, 0, 1e-3)

    def test_negative_warmup_rejected(self):
        with pytest.raises(ValueError, match="warmup_steps"):
            learning_rate_schedule(0, 10, 1e-3, warmup_steps=-1)

    def test_zero_decay_rejected(self):
        with pytest.raises(ValueError, match="decay_steps"):
            learning_rate_schedule(0, 10, 1e-3, decay_steps=0)

    def test_schedule_longer_than_run_rejected(self):
        """warmup + decay > total would silently erase the stable phase
        (the two windows overlapping is a config typo, not a schedule)."""
        with pytest.raises(ValueError, match="exceed total_training_steps"):
            learning_rate_schedule(0, 10, 1e-3, warmup_steps=6, decay_steps=6)

    def test_schedule_exactly_filling_the_run_is_valid(self):
        """Boundary: warmup + decay == total is legal (no stable phase,
        but nothing clips)."""
        lr = learning_rate_schedule(0, 10, 1e-3, warmup_steps=5, decay_steps=5)
        assert lr == pytest.approx(1e-3 / 5)
