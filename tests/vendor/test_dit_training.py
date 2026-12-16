"""End-to-end DiT training test: synthetic super-resolution via rectified flow.

This is the integration test no unit test can replace (the same philosophy
as the ring-task test in test_training.py): a real DiT is trained from
scratch on the 1000-sample synthetic set with AdamW + a WSD schedule and
sampled with the rectified-flow Euler solver, and the run must be both
*stable* and *converging* - the two properties the DiT implementation's
initialisation and signal propagation are responsible for.

What the assertions pin, and why each is the right witness:

* **initial loss ~ 2.0**: with the zero-init cascade the fresh model
  predicts v = 0, so the first losses must equal E||eps - x0||^2 ~ 2 for
  unit-variance standardised data. A wrong init (random-magnitude
  modulation) starts higher and noisier - this catches init regressions
  cheaply, before any convergence claim.
* **final loss far below init, monotone windows**: fast, smooth
  convergence without plateaus or spikes. A diverging or vanishing-
  gradient implementation cannot pass (spikes break monotonicity, a dead
  model stays at 2.0).
* **bounded gradient norms, finite activations**: no gradient clipping is
  used anywhere - if the model needed it, these bounds would fail. This
  is the "naturally stable" contract.
* **sampled super-resolution beats the low-resolution condition**: the
  model must add information (the task's whole point); the untrained
  control leg (noise-level MSE) proves the metric can fail, so the pass
  is meaningful - a metric that always passes would go unnoticed.

Runtime: the full training leg runs ~800 steps of a 2M-parameter DiT on
CPU (~4 minutes with the session's cores; seconds on a GPU). The model is
deliberately small enough for that and large enough to be a realistic
transformer training run (8 transformer blocks, packed attention, RoPE,
adaLN modulation, dual + single streams).

The training-procedure choices (AdamW, WSD shape, uniform-t sampling,
patch-2 tokens) are documented with their measured rationale in
``fixtures/dit_training.py``; they are configuration, not tuned constants.
"""

from __future__ import annotations

import os
import statistics

import pytest
import torch

from models.dit import DiTConfig, ImageVelocityModel
from fixtures.dit_training import (
    WSDSchedule,
    sample_superresolution,
    super_resolution_data,
    train_superresolution,
)
from fixtures.synthetic_images import lowres_cond
from training.rectified_flow import UniformTimeSampler

# ---- the training experiment's configuration ------------------------- #
# 2.0M parameters: hidden 128, 2 per-mode + 4 shared blocks, patch-2
# tokens (8x8 grid, 16-channel tokens), 4 attention heads of width 32.
TRAIN_STEPS = 800
TRAIN_BATCH = 64
PEAK_LR = 3e-3
WARMUP = 40
SAMPLING_SAMPLES = 16


def _build_model(seed: int = 0) -> ImageVelocityModel:
    torch.manual_seed(seed)
    config = DiTConfig(
        image_channels=4,
        cond_channels=4,
        hidden=128,
        heads=4,
        depth=2,
        depth_single=4,
        mlp_ratio=3.0,
        axes_dim=(8, 8, 8, 8),
    )
    return ImageVelocityModel(config, patch_size=2)


def _set_threads() -> int:
    """Use the session's cores for the heavy leg; returns the previous
    count so the caller can restore it (other tests expect the default)."""
    previous = torch.get_num_threads()
    cores = min(12, os.cpu_count() or 1)
    if cores > previous:
        torch.set_num_threads(cores)
    return previous


@pytest.fixture(scope="module")
def dataset():
    """The 1000-sample synthetic set + its low-resolution conditions."""
    images, conditions, loader = super_resolution_data(num_samples=1000, seed=0,
                                                       batch_size=TRAIN_BATCH)
    assert images.shape == (1000, 4, 16, 16)
    assert torch.equal(conditions, lowres_cond(images))
    assert len(loader.dataset) == 1000
    return images, conditions


@pytest.fixture(scope="module")
def trained_model(dataset):
    """The trained DiT (one 800-step run, shared by the convergence and
    sampling tests - training twice would double the suite's runtime for
    no extra signal)."""
    images, conditions = dataset
    previous_threads = _set_threads()
    try:
        model = _build_model()
        result = train_superresolution(
            model, images, conditions,
            total_steps=TRAIN_STEPS,
            peak_lr=PEAK_LR,
            warmup_steps=WARMUP,
            stable_steps=int(0.6 * TRAIN_STEPS),
            final_lr=1e-5,
            batch_size=TRAIN_BATCH,
            time_sampler=UniformTimeSampler(),
            seed=0,
        )
    finally:
        torch.set_num_threads(previous_threads)
    return model, result


class TestWSDSchedule:
    """Unit tests of the Warmup-Stable-Decay schedule: exact boundary
    arithmetic. Defect risk: a scheduler with an off-by-one at a phase
    boundary silently trains a different run than configured (e.g. a
    missing stable phase), and no loss assertion can localise it."""

    def test_phase_boundaries_are_exact(self):
        sched = WSDSchedule(peak_lr=1.0, total_steps=100, warmup_steps=20,
                            stable_steps=60, final_lr=0.1)
        assert sched.lr(0) == 0.0                      # warmup starts at zero
        assert sched.lr(10) == 0.5                     # linear midpoint
        assert sched.lr(20) == pytest.approx(1.0)      # warmup end -> peak
        assert sched.lr(59) == pytest.approx(1.0)      # last stable step
        assert sched.lr(60) == pytest.approx(1.0)      # decay start (continuous)
        mid = (60 + 100) / 2
        assert sched.lr(int(mid)) == pytest.approx((1.0 + 0.1) / 2, rel=1e-6)
        assert sched.lr(100) == pytest.approx(0.1)     # schedule end -> final

    def test_monotone_within_each_phase(self):
        sched = WSDSchedule(peak_lr=1.0, total_steps=100, warmup_steps=20, final_lr=0.0)
        lrs = [sched.lr(s) for s in range(101)]
        assert all(b >= a for a, b in zip(lrs[:21], lrs[1:21]))       # warmup up
        assert all(abs(b - 1.0) < 1e-12 for b in lrs[20:60])          # stable flat
        assert all(b <= a for a, b in zip(lrs[60:], lrs[61:]))        # decay down

    def test_zero_warmup_and_default_stable(self):
        sched = WSDSchedule(peak_lr=2.0, total_steps=10)
        assert sched.lr(0) == 2.0            # no warmup: full lr from step 0
        assert sched.stable_end == 6         # default stable = 60% of total
        sched2 = WSDSchedule(peak_lr=2.0, total_steps=10, warmup_steps=0,
                             stable_steps=10, final_lr=0.0)
        assert sched2.lr(10) == 0.0          # full-cosine decay to zero

    @pytest.mark.parametrize("bad", [
        dict(peak_lr=0.0, total_steps=10),
        dict(peak_lr=-1.0, total_steps=10),
        dict(peak_lr=1.0, total_steps=0),
        dict(peak_lr=1.0, total_steps=10, warmup_steps=-1),
        dict(peak_lr=1.0, total_steps=10, warmup_steps=6, stable_steps=5),
        dict(peak_lr=1.0, total_steps=10, stable_steps=11),
        dict(peak_lr=1.0, total_steps=10, final_lr=2.0),
        dict(peak_lr=1.0, total_steps=10, final_lr=-0.1),
        dict(peak_lr=1.0, total_steps=True),
    ])
    def test_invalid_configurations_fail_loudly(self, bad):
        """Failure paths: each guard protects a silent wrong-run - e.g.
        warmup > stable silently deletes the stable phase, final > peak
        makes the 'decay' phase grow the learning rate."""
        with pytest.raises(ValueError):
            WSDSchedule(**bad)

    def test_step_domain_is_validated(self):
        sched = WSDSchedule(peak_lr=1.0, total_steps=10)
        with pytest.raises(ValueError, match="non-negative"):
            sched.lr(-1)
        with pytest.raises(ValueError, match="beyond"):
            sched.lr(11)
        with pytest.raises(ValueError, match="non-negative"):
            sched.lr(1.5)


class TestTrainingConvergence:
    def test_model_is_small_but_realistic(self):
        """Defect risk: the test's convergence claims are only meaningful
        for a model that is genuinely a transformer training run - a
        degenerate model (or an accidentally-huge one that CI can't run)
        would make the whole experiment vacuous. ~2M parameters pins the
        intended scale."""
        model = _build_model()
        params = sum(p.numel() for p in model.parameters())
        assert 1e6 < params < 4e6

    def test_training_is_stable_and_converges(self, trained_model, dataset):
        """The core witness: stability + fast convergence, without any
        gradient clipping. See the module docstring for why each
        assertion is the right one."""
        model, result = trained_model
        losses = result.losses
        assert len(losses) == TRAIN_STEPS

        # --- stability: everything finite, gradients bounded, no blowup --
        assert all(l == l and abs(l) < 1e6 for l in losses)  # no NaN/Inf
        assert max(result.grad_norms) < 5.0, max(result.grad_norms)
        assert max(result.max_activations) < 100.0, max(result.max_activations)
        for p in model.parameters():
            assert torch.isfinite(p).all()

        # --- the init contract: fresh model = optimal constant predictor --
        init_window = statistics.mean(losses[:10])
        assert 1.8 < init_window < 2.2, init_window

        # --- fast convergence: big drop, no plateau, no spikes ----------
        final_window = statistics.mean(losses[-10:])
        assert final_window < 0.55, final_window
        assert final_window < 0.35 * init_window
        # window means must decrease across the run (small tolerance for
        # the stochastic flow-matching objective)
        window = TRAIN_STEPS // 10
        means = [statistics.mean(losses[i:i + window]) for i in range(0, TRAIN_STEPS, window)]
        for earlier, later in zip(means, means[1:]):
            assert later < earlier + 0.03, (means,)
        # no single-step loss spike above its local regime (explosion proxy)
        for i, loss in enumerate(losses[50:], start=50):
            local = losses[max(0, i - 25):i]
            assert loss < 3.0 * statistics.mean(local) + 1.0, (i, loss)


class TestSampling:
    def test_superresolution_beats_the_lowres_baseline(self, trained_model, dataset):
        """The end-to-end witness: Euler sampling from noise, conditioned
        on the low-resolution observation, must reconstruct the target
        better than the observation itself - the model must ADD the lost
        high-frequency information. Measured: ~0.60 vs ~0.87 (and 15/16
        per-sample wins); thresholds carry margin."""
        model, _ = trained_model
        images, conditions = dataset
        targets = images[:SAMPLING_SAMPLES]
        conds = conditions[:SAMPLING_SAMPLES]
        samples = sample_superresolution(model, conds, num_steps=25, seed=123)
        assert samples.shape == targets.shape

        mse_model = float((samples - targets).square().mean())
        mse_cond = float((conds - targets).square().mean())
        assert mse_model < 0.75, mse_model
        assert mse_model < 0.9 * mse_cond, (mse_model, mse_cond)
        # per-sample: the model must win for the large majority - an
        # aggregate win driven by one sample would not demonstrate a
        # generally-working super-resolution
        per_model = (samples - targets).square().mean(dim=(1, 2, 3))
        per_cond = (conds - targets).square().mean(dim=(1, 2, 3))
        wins = int((per_model < per_cond).sum())
        assert wins >= 12, wins

    def test_untrained_control_fails_the_sampling_metric(self, dataset):
        """Control leg: an untrained model samples noise-level images
        (MSE ~ 2, the E||eps - x0||^2 scale). Without this leg, a sampling
        metric that accidentally always passes would go unnoticed - the
        same discipline as the ring-task control in test_training.py."""
        images, conditions = dataset
        control = _build_model()
        samples = sample_superresolution(control, conditions[:SAMPLING_SAMPLES],
                                         num_steps=25, seed=123)
        mse_control = float((samples - images[:SAMPLING_SAMPLES]).square().mean())
        assert mse_control > 1.5, mse_control


class TestReproducibility:
    def test_same_seed_same_run(self, dataset):
        """Defect risk: the training loop must be a deterministic function
        of its seed (loader shuffle + noise/time draws all explicitly
        seeded) - if any randomness leaked from the global RNG, every
        convergence number in this suite would be unreproducible and the
        loss thresholds would flake. A short 60-step run is enough to
        prove it."""
        images, conditions = dataset
        previous_threads = _set_threads()
        try:
            runs = []
            for _ in range(2):
                model = _build_model()
                result = train_superresolution(
                    model, images, conditions,
                    total_steps=60, peak_lr=PEAK_LR, warmup_steps=10,
                    final_lr=1e-5, batch_size=TRAIN_BATCH,
                    time_sampler=UniformTimeSampler(), seed=0,
                )
                runs.append(result.losses)
        finally:
            torch.set_num_threads(previous_threads)
        assert runs[0] == runs[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
class TestTrainingCuda:
    def test_short_training_and_sampling_on_cuda(self, dataset):
        """Defect risk: device bugs (CPU rope constants, CPU noise draws)
        only appear under CUDA; a short leg proves the full training and
        sampling path stays on-device and converges in the same shape."""
        images, conditions = dataset
        model = _build_model().to("cuda")
        result = train_superresolution(
            model, images, conditions,
            total_steps=60, peak_lr=PEAK_LR, warmup_steps=10,
            final_lr=1e-5, batch_size=TRAIN_BATCH,
            time_sampler=UniformTimeSampler(), seed=0,
        )
        assert all(l < 1e6 and l == l for l in result.losses)
        assert statistics.mean(result.losses[-5:]) < 1.6  # learning started
        conds = conditions[:4].to("cuda")
        samples = sample_superresolution(model, conds, num_steps=10)
        assert samples.is_cuda and samples.shape == conds.shape
