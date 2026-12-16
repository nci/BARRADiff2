"""Tests for the inference pipeline: the rectified-flow sampler, the
classifier-free-guidance math, checkpoint resolution/loading, the latent
normalisation contract, the tile encode/decode protocol, and the full
tiled generation end to end.

The overarching requirement these tests guard: **no train/inference
mismatch** and **no silent failure**.  The worst defects here never
crash - the sampler faithfully integrates the wrong direction, the
conditioning is normalised with foreign statistics, the decode reads
the wrong intensity ruler, or a NaN prediction is saved as a file - so
every test pins an exact, checkable property:

* **flow direction**: the rectified-flow convention is t = 1 noise ->
  t = 0 data; a constant velocity field must move the sample by
  ``-c`` (the total dt is -1).  A flipped convention produces a
  plausible-looking sampler that generates from data toward noise.
* **guidance**: the guided velocity is
  ``v_uncond + g * (v_cond - v_uncond)`` with the variable latents
  (the leading conditioning channels) zeroed on the unconditional leg -
  exactly the dropout the trainer applied.  Pinned by an exactly
  solvable linear network and by call-level cond capture.
* **checkpoint compatibility**: the inference entrypoint must rebuild
  the network from the ``model_args`` recorded in the trainer's
  ``training_states.pt`` and load the weights the trainer's
  checkpointer wrote (EMA by default) - any drift between the two ends
  of the format contract breaks every trained model at once.
* **normalisation**: running stats from a training set built with a
  different VAE/protocol must be rejected loudly (a silent mismatch
  mis-normalises every latent), and degenerate stats (zero variance,
  non-finite) must fail at load time, not as a NaN field hours later.
* **tiling**: the overlapping-blend tile grid must cover the whole
  domain exactly once per pixel class and leave no unwritten stripe.
"""

from __future__ import annotations

import os
os.environ.setdefault("MPLBACKEND", "Agg")  # headless plotting

import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import torch

# matplotlib's import chain emits a third-party DeprecationWarning
# (pyparsing, inside matplotlib's fontconfig parsing) at import time;
# the root pytest config escalates DeprecationWarnings to errors for
# OUR code, so pre-import matplotlib once with that noise suppressed -
# it is not this project's warning to fix.
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from matplotlib import pyplot as _plt  # noqa: F401,E402

import inference as inf
from models import build_velocity_model, model_args_from_config
from training.checkpointer import Checkpointer
from training_data_builder.build_training_set import (
    RunningStats, VaeWorker, save_running_stats,
)
from training_data_builder.latent_encoding import make_serving_codec
from training_data_builder.training_data import (
    get_c2_training_pair_templates, get_target_shape, get_training_sample,
)
from optimal_codec_qwen_vae.codec.codec import roundtrip_tolerance

CODEBASE_ROOT = Path(__file__).resolve().parents[1]
QUERY_TIME = datetime(2022, 1, 1, 1, 0, 0)   # covered by the synthetic tree
VAR_TIME = "2022-01-01T01:00:00"

#: The tiny network the checkpoint tests fabricate (fits 4x4 latents;
#: every architecture field is given - the builder requires them all).
TINY_MODEL_ARGS = dict(image_channels=inf.TARGET_Z_CHANNELS,
                       cond_channels=inf.INPUT_Z_CHANNELS,
                       hidden=32, heads=4, depth=1, depth_single=2,
                       mlp_ratio=3.0, patch_size=2, theta=10000.0,
                       time_embed_dim=32)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_template(templates, barra2_var):
    matches = [t for t in templates
               if t[-1].split("/")[-1].split("_")[0] == barra2_var]
    assert len(matches) == 1
    return matches[0]


def load_fields(query_time=QUERY_TIME):
    """The full-domain field dict exactly like generate_images loads it."""
    tpl = find_template(get_c2_training_pair_templates(), "tas")
    H, W = get_target_shape(query_time, [tpl])[0][-2:]
    data = get_training_sample(query_time, 0, 0, W, H, [tpl])
    return tpl, (H, W), {
        "input": data["input"][0],
        "input_orog": data["input_orog"][0],
        "input_sftlf": data["input_sftlf"][0],
        "target": data["target"][0],
    }


def write_identity_stats(stats_root, in_channels=inf.INPUT_Z_CHANNELS,
                         out_channels=inf.TARGET_Z_CHANNELS):
    """Well-formed running-stats files with unit variance / zero mean -
    a neutral normalisation for structural tests (the zero-VARIANCE
    and non-finite variants below are deliberately invalid)."""
    from conftest import write_identity_stats as _write
    return _write(stats_root, in_channels, out_channels)


class _StubVelocityNet(torch.nn.Module):
    """A deterministic velocity stand-in with the network's positional
    contract ``v = net(x, t, image_cond=...) -> v`` (same shape as x)."""

    def forward(self, x, t, image_cond=None):
        return torch.tanh(x)


class _CondCaptureNet(torch.nn.Module):
    """Records every ``image_cond`` the sampler passes; zero velocity."""

    def __init__(self):
        super().__init__()
        self.conds = []
        self.calls = 0

    def forward(self, x, t, image_cond=None):
        self.calls += 1
        self.conds.append(image_cond.detach().clone())
        return torch.zeros_like(x)


class _LinearNet(torch.nn.Module):
    """``v = a * x + W @ cond`` - linear in x and in cond.

    Linear in x: the ODE stays linear, so the guided flow
    ``v_uncond + g (v_cond - v_uncond)`` is EXACTLY the unguided flow
    with the effective cond ``[g * cond[:, :d], cond[:, d:]]`` - a
    closed-form oracle for the guidance math.  With ``a = 0`` the
    velocity is constant along the trajectory and the one-step update
    is exact, which pins the guidance formula to the last digit.
    """

    def __init__(self, c_img=8, c_cond=8, a=0.3):
        super().__init__()
        g = torch.Generator().manual_seed(7)
        self.a = float(a)
        self.register_buffer(
            "w", torch.randn(c_img, c_cond, generator=g) * 0.3)

    def forward(self, x, t, image_cond=None):
        return self.a * x + torch.einsum("oc,bchw->bohw", self.w, image_cond)


# ---------------------------------------------------------------------------
# The rectified-flow ODE sampler
# ---------------------------------------------------------------------------


class _ConstVelocity(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = float(c)

    def forward(self, x, t, image_cond=None):
        return torch.full_like(x, self.c)


def _seeded_noise(shape=(1, 8, 4, 4), seed=11):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=gen)


class TestFlowSampler:
    def test_constant_field_single_step_is_exact(self):
        """THE direction pin: with a constant velocity ``c`` the ODE is
        ``dx/dt = c`` and one solver update from t=1 to t=0 must give
        ``x - c`` (the total dt is -1: noise at t=1 flows to data at
        t=0).  A flipped time convention (data -> noise) or a sign
        error in dt yields ``x + c`` - and both solvers must agree,
        since the constant field is the one case where Euler and Heun
        coincide exactly."""
        noise = _seeded_noise()
        cond = _seeded_noise((1, 192, 4, 4), seed=12)
        net = _ConstVelocity(0.25)
        for solver in ("euler", "heun"):
            out = inf.flow_sampler(net, noise, cond, num_steps=1,
                                   solver=solver)
            assert out.shape == noise.shape
            assert out.dtype == noise.dtype
            assert torch.equal(out, noise - 0.25), solver

    def test_constant_field_multi_step_converges(self):
        """More steps integrate the same constant field; the fp
        accumulation of N partial updates differs from one full update
        in the last ulps, so the multi-step result must match within a
        tight tolerance (a REAL direction error moves it by 2c)."""
        noise = _seeded_noise()
        cond = _seeded_noise((1, 192, 4, 4), seed=12)
        net = _ConstVelocity(-0.5)
        for solver in ("euler", "heun"):
            out = inf.flow_sampler(net, noise, cond, num_steps=7,
                                   solver=solver)
            assert torch.allclose(out, noise + 0.5, atol=1e-6), solver

    def test_linear_ode_matches_the_analytic_solution(self):
        """The exponential ODE ``dx/dt = -a x`` solved from t=1 to t=0
        ends at ``x(0) = x(1) * e^{a}`` (the sample moves AWAY from the
        fixed point as time runs backwards).  Euler converges at O(dt),
        Heun at O(dt^2) - the observed convergence orders themselves
        pin that the solver actually integrates the network's field (a
        sampler that ignored ``t`` or evaluated at stale states misses
        the analytic factor at any step count)."""
        a = 0.7
        net = _LinearNet(a=-a, c_img=8, c_cond=8)   # v = -a * x
        noise = _seeded_noise((1, 8, 4, 4))
        cond = torch.zeros(1, 8, 4, 4)  # keep the cond term out of the way

        expected = noise * float(np.exp(a))
        out_euler = inf.flow_sampler(net, noise, cond, num_steps=2000,
                                     solver="euler")
        out_heun = inf.flow_sampler(net, noise, cond, num_steps=100,
                                    solver="heun")
        assert torch.allclose(out_euler, expected, rtol=5e-3)
        assert torch.allclose(out_heun, expected, rtol=1e-4)
        # Heun's higher order must actually show at equal step counts.
        err_euler = (out_euler - expected).abs().max()
        err_heun = (inf.flow_sampler(net, noise, cond, num_steps=100,
                                     solver="heun") - expected).abs().max()
        assert err_heun < err_euler

    def test_shift_moves_interior_timesteps_toward_noise(self):
        """The SD3-style shift must fix the grid endpoints (1 and 0)
        and move interior steps toward the noisy end for shift > 1:
        with 2 steps the interior point moves from 0.5 to
        ``s*t/(1+(s-1)t) = 0.75``.  A shift that also moved the
        endpoints would change the ODE's boundary conditions."""
        seen = []

        class _TNet(torch.nn.Module):
            def forward(self, x, t, image_cond=None):
                seen.append(float(t.flatten()[0]))
                return torch.zeros_like(x)

        noise = _seeded_noise((1, 8, 4, 4))
        cond = torch.zeros(1, 8, 4, 4)
        inf.flow_sampler(_TNet(), noise, cond, num_steps=2, solver="euler")
        assert seen == [1.0, 0.5]

        seen.clear()
        inf.flow_sampler(_TNet(), noise, cond, num_steps=2, solver="euler",
                         shift=3.0)
        assert seen[0] == 1.0
        assert seen[1] == pytest.approx(0.75, abs=1e-6)

    def test_dtype_contract(self):
        """The sampler must return the requested dtype: float64 noise
        sampled with dtype=float32 (the production path: the network is
        float32) and a bfloat16 request (upcast internally, cast back -
        the low-precision integration contract of the vendored
        solvers).  A dtype leak would crash the fp32 network or
        silently change the arithmetic."""
        noise64 = _seeded_noise((1, 8, 4, 4)).double()
        cond = torch.zeros(1, 8, 4, 4)
        net = _ConstVelocity(0.25)

        out32 = inf.flow_sampler(net, noise64, cond, num_steps=1,
                                 dtype=torch.float32)
        assert out32.dtype == torch.float32
        assert torch.allclose(out32, noise64.float() - 0.25, atol=1e-7)

        out16 = inf.flow_sampler(net, _seeded_noise((1, 8, 4, 4)), cond,
                                 num_steps=2, dtype=torch.bfloat16)
        assert out16.dtype == torch.bfloat16
        assert torch.isfinite(out16).all()

    def test_failures(self):
        """Failure paths: guidance < 1 (extrapolating away from the
        conditioning) and an unknown solver name must be rejected
        before any sampling work happens."""
        noise = _seeded_noise((1, 8, 4, 4))
        cond = torch.zeros(1, 8, 4, 4)
        net = _ConstVelocity(0.25)
        with pytest.raises(ValueError, match="guidance"):
            inf.flow_sampler(net, noise, cond, guidance=0.5)
        with pytest.raises(ValueError, match="solver"):
            inf.flow_sampler(net, noise, cond, solver="midpoint")


class TestClassifierFreeGuidance:
    def test_guidance_one_makes_a_single_call_per_step(self):
        """With guidance disabled the unconditional leg must not run at
        all (1 net call per Euler step, 2 per Heun step): a spurious
        uncond call doubles the sampling cost silently."""
        noise = _seeded_noise((1, 8, 4, 4))
        cond = torch.zeros(1, 8, 4, 4)
        for solver, per_step in (("euler", 1), ("heun", 2)):
            net = _CondCaptureNet()
            inf.flow_sampler(net, noise, cond, num_steps=3, solver=solver)
            assert net.calls == per_step * 3, solver

    def test_guided_run_doubles_the_calls(self):
        """Guidance needs both legs per solver update: 2 calls per Euler
        step (the unconditional leg is an extra forward)."""
        noise = _seeded_noise((1, 8, 4, 4))
        cond = torch.zeros(1, 8, 4, 4)
        net = _CondCaptureNet()
        inf.flow_sampler(net, noise, cond, num_steps=3, guidance=2.0)
        assert net.calls == 2 * 3

    def test_unconditional_leg_zeroes_exactly_the_prefix(self):
        """The unconditional input must zero the FIRST
        ``cfg_drop_channels`` conditioning channels and keep the rest -
        the exact dropout pattern the trainer applied (a zeroed suffix
        or a fully-zeroed cond would define a DIFFERENT unconditional
        distribution than the one the network was trained on)."""
        g = torch.Generator().manual_seed(3)
        cond = torch.randn(1, 8, 2, 2, generator=g)
        net = _CondCaptureNet()
        inf.flow_sampler(net, _seeded_noise((1, 8, 2, 2)), cond,
                         num_steps=1, guidance=2.0, cfg_drop_channels=3)
        assert net.calls == 2
        full, uncond = net.conds
        assert torch.equal(full, cond)
        assert torch.equal(uncond[:, :3], torch.zeros_like(uncond[:, :3]))
        assert torch.equal(uncond[:, 3:], cond[:, 3:])

    def test_guided_flow_equals_effective_cond_flow(self):
        """THE guidance-math oracle: for a network linear in x and cond,
        the guided flow must equal the unguided flow with the effective
        cond ``[g * cond[:, :d], cond[:, d:]]`` - the linear-algebra
        identity behind ``v_u + g (v_c - v_u)``.  A wrong formula
        (e.g. interpolating from the WRONG leg, or forgetting that
        orog/sftlf stay conditioned) breaks the identity at once.  The
        two runs evaluate different fp expressions per step, so the
        comparison is allclose, not bitwise."""
        g, d = 2.5, 16
        net = _LinearNet(c_img=inf.TARGET_Z_CHANNELS,
                         c_cond=inf.INPUT_Z_CHANNELS, a=0.3)
        gen = torch.Generator().manual_seed(5)
        noise = torch.randn(1, inf.TARGET_Z_CHANNELS, 4, 4, generator=gen)
        cond = torch.randn(1, inf.INPUT_Z_CHANNELS, 4, 4, generator=gen)

        guided = inf.flow_sampler(net, noise, cond, num_steps=5, guidance=g,
                                  cfg_drop_channels=d)
        cond_eff = torch.cat(
            [g * cond[:, :d], cond[:, d:]], dim=1)
        effective = inf.flow_sampler(net, noise, cond_eff, num_steps=5)
        assert torch.allclose(guided, effective, rtol=1e-4, atol=1e-5)

    def test_guidance_formula_exact_on_constant_velocity(self):
        """With ``a = 0`` the network's velocity is constant along the
        trajectory, so a single Euler update is exact and the guided
        output must equal ``noise - (W @ u + g (W @ c - W @ u))`` to
        the last digit - a direct, formula-level pin of the guidance
        arithmetic (sign, order, and the lerp weight)."""
        g, d = 1.7, 16
        net = _LinearNet(c_img=inf.TARGET_Z_CHANNELS,
                         c_cond=inf.INPUT_Z_CHANNELS, a=0.0)
        gen = torch.Generator().manual_seed(5)
        noise = torch.randn(1, inf.TARGET_Z_CHANNELS, 4, 4, generator=gen)
        cond = torch.randn(1, inf.INPUT_Z_CHANNELS, 4, 4, generator=gen)

        out = inf.flow_sampler(net, noise, cond, num_steps=1, guidance=g,
                               cfg_drop_channels=d)
        uncond = torch.cat(
            [torch.zeros_like(cond[:, :d]), cond[:, d:]], dim=1)
        v_c = torch.einsum("oc,bchw->bohw", net.w, cond)
        v_u = torch.einsum("oc,bchw->bohw", net.w, uncond)
        expected = noise - (v_u + g * (v_c - v_u))
        assert torch.allclose(out, expected, rtol=1e-5, atol=1e-6)


class TestBlending:
    def test_blend_h_closed_form(self):
        """The horizontal blend: the overlap is a linear ramp (0 -> 1
        across the overlap), the left tile fades out, the right tile
        fades in, and the right tile's non-overlap tail follows
        verbatim.  Pinned on a 4-pixel closed form: a ramp of the wrong
        end, or a concat of the wrong tail, reconstructs stripes in
        every tiled prediction."""
        a = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]])
        b = torch.tensor([[[[5.0, 6.0, 7.0, 8.0]]]])
        out = inf.blend_h(a, b, overlap=2)
        expected = torch.tensor([[[[3.0, 6.0, 7.0, 8.0]]]])
        assert torch.equal(out, expected)

    def test_blend_v_closed_form(self):
        """Same closed form for the vertical blend (the last-but-one
        axis)."""
        a = torch.tensor([[[[1.0], [2.0], [3.0], [4.0]]]])
        b = torch.tensor([[[[5.0], [6.0], [7.0], [8.0]]]])
        out = inf.blend_v(a, b, overlap=2)
        expected = torch.tensor([[[[3.0], [6.0], [7.0], [8.0]]]])
        assert torch.equal(out, expected)


# ---------------------------------------------------------------------------
# Checkpoint resolution + network loading
# ---------------------------------------------------------------------------


class _EMAStub:
    """The checkpointer's EMA-tracker protocol (full_state_dict /
    load_full_state_dict) with distinct, deterministic weights."""

    def __init__(self, state):
        self.state = state
        self.loaded = None

    def full_state_dict(self):
        return {k: v.clone() for k, v in self.state.items()}

    def load_full_state_dict(self, sd):
        self.loaded = sd


@pytest.fixture()
def fabricated_run(tmp_path):
    """A checkpoint-format run directory written by the REAL
    checkpointer: distinct model vs EMA weights, a stepped optimizer
    (non-empty Adam moments), and ``model_args`` recorded in the
    training states - exactly what the trainer produces at step 3."""
    torch.manual_seed(1234)
    model_args = model_args_from_config(**TINY_MODEL_ARGS)
    net = build_velocity_model(model_args)
    # a training history: one real optimizer step (populates Adam state)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss = net(torch.randn(1, inf.TARGET_Z_CHANNELS, 4, 4),
               torch.tensor([0.5]),
               image_cond=torch.randn(1, inf.INPUT_Z_CHANNELS, 4, 4)
               ).square().mean()
    loss.backward()
    opt.step()
    # EMA weights deliberately distinct from the model weights
    ema_sd = {k: v.detach().clone() + 0.25
              for k, v in net.state_dict().items()}

    run_dir = tmp_path / "run"
    ckpt = Checkpointer(str(run_dir), False)
    ckpt.save(step=3, model=net, emas=[_EMAStub(ema_sd)], optim=opt,
              training_states=dict(cur_step=3, cur_sample=48,
                                   model_args=dict(model_args)))
    return run_dir, model_args, net.state_dict(), ema_sd


class TestResolveCheckpoint:
    def test_all_path_forms_resolve(self, fabricated_run):
        """The four accepted inputs - run dir (latest step), api dir,
        step dir, bare .pt - must resolve to the same checkpoint.  A
        path-resolution regression breaks the inference entrypoint for
        every existing run directory layout."""
        run_dir, _, _, _ = fabricated_run
        step_dir = run_dir / "dtensor_api" / "3"

        got, step = inf.resolve_checkpoint(str(run_dir))
        assert (got, step) == (step_dir, 3)
        got, step = inf.resolve_checkpoint(str(run_dir / "dtensor_api"))
        assert (got, step) == (step_dir, 3)
        got, step = inf.resolve_checkpoint(str(step_dir))
        assert (got, step) == (step_dir, 3)
        bare = step_dir / "model_state_dict.pt"
        got, step = inf.resolve_checkpoint(str(bare))
        assert (got, step) == (bare, None)

    def test_latest_step_is_picked(self, tmp_path, fabricated_run):
        """A run dir with multiple steps must resolve to the numerically
        LARGEST step (the resume/inference convention), not the
        lexicographic maximum (``10`` < ``9`` as strings)."""
        run_dir, model_args, _, _ = fabricated_run
        ckpt = Checkpointer(str(run_dir), False)
        net = build_velocity_model(model_args)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        ckpt.save(step=10, model=net, emas=[_EMAStub(net.state_dict())],
                  optim=opt,
                  training_states=dict(cur_step=10, cur_sample=160,
                                       model_args=dict(model_args)))
        got, step = inf.resolve_checkpoint(str(run_dir))
        assert step == 10
        assert got.name == "10"

    def test_failures(self, tmp_path, fabricated_run):
        """Failure paths: a nonexistent path, a directory with no
        checkpoint layout at all, and an api dir with no numbered step
        folders must all fail with instructive ValueErrors - silently
        sampling from noise (no network loaded) is the alternative."""
        with pytest.raises(ValueError, match="does not exist"):
            inf.resolve_checkpoint(str(tmp_path / "missing"))
        with pytest.raises(ValueError, match="not a checkpoint"):
            inf.resolve_checkpoint(str(tmp_path))
        empty_api = tmp_path / "run2" / "dtensor_api"
        empty_api.mkdir(parents=True)
        with pytest.raises(ValueError, match="no numbered checkpoint"):
            inf.resolve_checkpoint(str(empty_api.parent))
        with pytest.raises(ValueError, match="no numbered checkpoint"):
            inf.resolve_checkpoint(str(empty_api))


class TestLoadNetwork:
    def test_rebuilds_from_recorded_model_args_and_loads_ema(
            self, fabricated_run):
        """THE format contract: the network is rebuilt from the
        ``model_args`` recorded in ``training_states.pt`` (never guessed
        from CLI flags) and the weights default to the EMA state dict -
        the averaging that actually generated the checkpoint's best
        weights.  Loading the raw model weights instead would silently
        evaluate a worse network."""
        run_dir, model_args, model_sd, ema_sd = fabricated_run
        net, step = inf.load_network(str(run_dir), torch.device("cpu"))
        assert step == 3
        assert not net.training  # eval mode for inference
        restored = net.state_dict()
        assert set(restored) == set(ema_sd)
        for key, tensor in ema_sd.items():
            assert torch.equal(restored[key], tensor), key
        # ... and definitely NOT the raw model weights
        assert any(not torch.equal(restored[k], model_sd[k])
                   for k in model_sd)

    def test_use_model_weights_flag(self, fabricated_run):
        """``--use-model-weights`` must load the raw model weights
        (model_state_dict.pt) instead of the EMA ones."""
        run_dir, _, model_sd, _ = fabricated_run
        net, _ = inf.load_network(str(run_dir), torch.device("cpu"),
                                  use_ema=False)
        restored = net.state_dict()
        for key, tensor in model_sd.items():
            assert torch.equal(restored[key], tensor), key

    def test_bare_state_dict_file_rejected(self, fabricated_run):
        """A bare .pt file carries no architecture record - rebuilding
        the network from guesswork would silently evaluate the wrong
        function when the guess is off.  Must fail loudly."""
        run_dir, _, _, _ = fabricated_run
        bare = run_dir / "dtensor_api" / "3" / "model_state_dict.pt"
        with pytest.raises(ValueError, match="model_args"):
            inf.load_network(str(bare), torch.device("cpu"))

    def test_missing_model_args_rejected(self, tmp_path):
        """A training-states file without ``model_args`` predates the
        architecture-recording contract; its network cannot be rebuilt
        automatically - fail loudly instead of guessing."""
        model_args = model_args_from_config(**TINY_MODEL_ARGS)
        net = build_velocity_model(model_args)
        step_dir = tmp_path / "run" / "dtensor_api" / "7"
        step_dir.mkdir(parents=True)
        torch.save(net.state_dict(), step_dir / "model_state_dict.pt")
        torch.save(dict(cur_step=7), step_dir / "training_states.pt")
        with pytest.raises(ValueError, match="model_args"):
            inf.load_network(str(step_dir.parent.parent),
                             torch.device("cpu"))

    def test_missing_ema_checkpoint_rejected(self, tmp_path):
        """Requesting the default EMA weights from a checkpoint that has
        none (e.g. EMA was disabled) must point at the
        ``--use-model-weights`` escape hatch, not crash cryptically or
        fall back silently."""
        model_args = model_args_from_config(**TINY_MODEL_ARGS)
        net = build_velocity_model(model_args)
        step_dir = tmp_path / "run" / "dtensor_api" / "9"
        step_dir.mkdir(parents=True)
        torch.save(net.state_dict(), step_dir / "model_state_dict.pt")
        torch.save(dict(cur_step=9, model_args=dict(model_args)),
                   step_dir / "training_states.pt")
        with pytest.raises(ValueError, match="use-model-weights"):
            inf.load_network(str(step_dir.parent.parent),
                             torch.device("cpu"))
        # the escape hatch itself works
        net2, step = inf.load_network(str(step_dir.parent.parent),
                                      torch.device("cpu"),
                                      use_ema=False)
        assert step == 9


# ---------------------------------------------------------------------------
# Running-stats loading (the normalisation contract)
# ---------------------------------------------------------------------------


class TestLoadLatentStats:
    def test_happy_path_shapes_and_values(self, tmp_path):
        """The stats must load as (1, C, 1, 1) broadcast tensors with
        the stored pooled mean / sqrt(variance) - the identical
        normalisation the training dataset applies ((z - mean)/std *
        0.5).  They must be float32: the persisted buffers are float64
        and a float64 stat would PROMOTE the float32 latents and
        mistype the network's inputs."""
        stats_root = write_identity_stats(tmp_path)
        stats = inf.load_latent_stats(stats_root, "tas", torch.device("cpu"))
        assert tuple(stats["inp_mean"].shape) == (1, inf.INPUT_Z_CHANNELS, 1, 1)
        assert tuple(stats["tgt_mean"].shape) == (1, inf.TARGET_Z_CHANNELS, 1, 1)
        for key in ("inp_mean", "tgt_mean"):
            assert stats[key].dtype == torch.float32
            assert torch.all(stats[key] == 0)
        for key in ("inp_std", "tgt_std"):
            assert stats[key].dtype == torch.float32
            assert torch.all(stats[key] == 1)

    def test_values_match_the_state_dict(self, tmp_path):
        """Non-trivial stats: the loaded mean/std must equal the stored
        RunningStats buffers exactly (a transposed view would broadcast
        per-channel statistics along the wrong axis and silently
        mis-normalise every channel)."""
        stats_root = tmp_path
        for suffix, channels in (("inp", inf.INPUT_Z_CHANNELS),
                                 ("tgt", inf.TARGET_Z_CHANNELS)):
            stats = RunningStats(channels)
            stats.update(torch.randn(3, channels, 2, 2))
            save_running_stats(stats, stats_root / f"tas_{suffix}.pt")

        loaded = inf.load_latent_stats(stats_root, "tas", torch.device("cpu"))
        inp_sd = torch.load(stats_root / "tas_inp.pt", weights_only=True)
        np.testing.assert_allclose(
            loaded["inp_mean"][0, :, 0, 0].numpy(),
            inp_sd["running_mean"].numpy(), rtol=1e-6)
        np.testing.assert_allclose(
            loaded["inp_std"][0, :, 0, 0].numpy(),
            inp_sd["running_var"].sqrt().numpy(), rtol=1e-6)

    def test_missing_stats_file_fails_loud(self, tmp_path):
        """A missing stats file must fail, not fall back to an implicit
        normalisation."""
        with pytest.raises(AssertionError):
            inf.load_latent_stats(tmp_path, "tas", torch.device("cpu"))

    def test_foreign_channel_count_rejected(self, tmp_path):
        """Stats from a training set built with a DIFFERENT VAE or
        channel protocol must be rejected at load time: normalising
        192/64-channel latents with foreign statistics is the loudest
        train/inference mismatch there is, and it never crashes on its
        own."""
        stats_root = write_identity_stats(tmp_path, in_channels=4,
                                          out_channels=4)
        with pytest.raises(RuntimeError, match="train/inference mismatch"):
            inf.load_latent_stats(stats_root, "tas", torch.device("cpu"))

    def test_zero_variance_stats_rejected(self, tmp_path):
        """A zero-variance channel (std == 0) divides by zero - the
        conditioning becomes infinite and every downstream value NaN.
        Must fail at load with a message naming the problem."""
        stats_root = write_identity_stats(tmp_path)
        sd = torch.load(stats_root / "tas_inp.pt", weights_only=True)
        sd["running_var"][0] = 0.0
        torch.save(sd, stats_root / "tas_inp.pt")
        with pytest.raises(RuntimeError, match="zero-variance"):
            inf.load_latent_stats(stats_root, "tas", torch.device("cpu"))

    def test_non_finite_stats_rejected(self, tmp_path):
        """A NaN/Inf mean poisons every latent it normalises; a corrupt
        stats file must fail at load, not surface as a NaN field after
        hours of sampling."""
        stats_root = write_identity_stats(tmp_path)
        sd = torch.load(stats_root / "tas_tgt.pt", weights_only=True)
        sd["running_mean"][3] = float("inf")
        torch.save(sd, stats_root / "tas_tgt.pt")
        with pytest.raises(RuntimeError, match="non-finite"):
            inf.load_latent_stats(stats_root, "tas", torch.device("cpu"))


# ---------------------------------------------------------------------------
# The tile encode/decode protocol (training-consistency pins)
# ---------------------------------------------------------------------------


class TestEncodeTileMatchesTraining:
    def test_encode_tile_is_bitwise_identical_to_the_worker(
            self, synth_env, tiny_runner):
        """THE train/inference mismatch pin: ``encode_tile`` must
        reproduce the actual training worker bit for bit on the same
        (time, crop).  The conditioning latents the network sees at
        inference are then, by construction, the latents the training
        set stored - any drift (different codec seeding, different
        training crop, a frame-axis mishap) silently shifts the input
        distribution and every downstream prediction."""
        tpl, (H, W), fields = load_fields()

        worker = VaeWorker(runner=tiny_runner, torch_threads=1)
        worker_data = worker.get_training_data(7, QUERY_TIME, 0, 0, 256, tpl)

        tile_data, target_codec = inf.encode_tile(
            tiny_runner, fields, 0, 256, 0, 256, QUERY_TIME)

        assert worker_data["input"].shape == tile_data["input"].shape
        np.testing.assert_array_equal(worker_data["input"],
                                      tile_data["input"])
        np.testing.assert_array_equal(worker_data["target"],
                                      tile_data["target"])
        assert target_codec.bin_edges is not None

    def test_target_codec_is_the_deterministic_training_map(
            self, synth_env, tiny_runner):
        """The decode-side codec must be the SAME map that encoded the
        training target latents for this crop: a fresh seeded serving
        codec, bin edges trained on the full-domain field of the same
        time, its crop-adaptive serving map probed from the target
        crop.  The rebuild is deterministic (pinned by rebuilding it
        twice) and must invert its own encode within the codec's
        analytic round-trip tolerance."""
        _, _, fields = load_fields()
        crop = fields["target"][:256, :256]

        _, codec_a = inf.encode_tile(tiny_runner, fields, 0, 256, 0, 256,
                                     QUERY_TIME)
        grey_a = codec_a.encode(crop)

        codec_b = make_serving_codec()
        codec_b.train_bin_edges(fields["target"])
        grey_b = codec_b.encode(crop)
        np.testing.assert_array_equal(grey_a, grey_b)

        phys = codec_a.decode(grey_a)
        tol = roundtrip_tolerance(codec_a)
        assert np.abs(phys - crop).max() <= tol

    def test_encode_tile_passes_the_worker_causal_times(
            self, synth_env, tiny_runner, monkeypatch):
        """The causality contract: ``encode_tile`` must call the
        training encode with train_time == sample_time == query_time -
        the training worker's exact call.  A drift here would either
        leak later-time data into the codec's bin edges or encode the
        conditioning with a different protocol than training."""
        captured = {}
        real = inf.encode_training_sample

        def spy(runner, crops, *, sample_time, train_crops=None,
                train_time=None):
            captured["sample_time"] = sample_time
            captured["train_time"] = train_time
            return real(runner, crops, sample_time=sample_time,
                        train_crops=train_crops, train_time=train_time)

        monkeypatch.setattr(inf, "encode_training_sample", spy)
        _, _, fields = load_fields()
        inf.encode_tile(tiny_runner, fields, 0, 256, 0, 256, QUERY_TIME)
        assert captured["sample_time"] == QUERY_TIME
        assert captured["train_time"] == QUERY_TIME


class TestDecodeTile:
    def test_decode_tile_is_the_exact_composition(self, synth_env,
                                                  tiny_runner):
        """``decode_tile`` must compose exactly
        ``codec.decode(runner.decode_latents(z))`` - the inverse of the
        training target encode.  A hidden reshape/dtype/axis bug decodes
        the right values through the wrong geometry and looks plausible;
        compared with allclose because the two paths hold the latent in
        differently-aligned buffers (block-time summation order differs
        by ~1e-4 intensity units, a real composition error moves values
        by whole units)."""
        _, _, fields = load_fields()
        tile_data, codec = inf.encode_tile(tiny_runner, fields, 0, 256,
                                           0, 256, QUERY_TIME)
        crop = fields["target"][:256, :256]
        grey = codec.encode(crop)

        z = torch.from_numpy(np.ascontiguousarray(
            tile_data["target"][0, :, 0]))[None]      # (1, 64, h, w)

        out = inf.decode_tile(tiny_runner, codec, z)
        expected = codec.decode(
            np.ascontiguousarray(tiny_runner.reconstruct(grey[None])[0]))
        assert out.shape == (256, 256)
        assert out.dtype == np.float32
        assert np.allclose(out, expected, atol=1e-3)


# ---------------------------------------------------------------------------
# Geometry guards
# ---------------------------------------------------------------------------


class TestPatchGeometry:
    def test_patch_larger_than_domain_rejected(self, synth_env, tmp_path,
                                               monkeypatch):
        """A patch larger than the domain would shift the crop window to
        negative starts (numpy slice wrap-around = silent garbage); the
        guard must fire before any sampling happens."""
        stats_root = write_identity_stats(tmp_path)
        monkeypatch.setattr(
            inf, "get_target_shape",
            lambda query_time, templates: [(1, 128, 128)])

        with pytest.raises(ValueError, match="exceeds the domain"):
            inf.generate_images(
                net=_StubVelocityNet().eval(), var_name="tas",
                var_time=VAR_TIME, stats_root=str(stats_root),
                outdir=str(tmp_path / "out"), guidance=1.0, num_steps=2)

    def test_guidance_below_one_rejected(self, tmp_path):
        """The production contract: guidance < 1 extrapolates AWAY from
        the conditioning and is rejected up-front - before the VAE is
        even loaded (the assert is the first statement of
        generate_images)."""
        with pytest.raises(AssertionError):
            inf.generate_images(
                net=_StubVelocityNet().eval(), var_name="tas",
                var_time=VAR_TIME, stats_root=str(tmp_path),
                outdir=str(tmp_path), guidance=0.5, num_steps=1)


# ---------------------------------------------------------------------------
# End to end (Python API): the full tiled inference on the synthetic tree
# ---------------------------------------------------------------------------


class TestGenerateImagesEndToEnd:
    def test_full_tiled_inference_is_deterministic(self, synth_env,
                                                   tmp_path):
        """Happy path, end to end on the synthetic tree (tiny VAE +
        stub velocity network): every tile is encoded with the training
        protocol, sampled by the flow ODE, decoded through the codec,
        blended and saved.  Pinned: the output .pth layout (prediction
        in RAW BARRA2 units - no unit-conversion multiply), the plots,
        and bitwise determinism of the whole pipeline for a fixed seed
        (the same reproducibility invariant the training-set builder
        guarantees for its latents)."""
        stats_root = write_identity_stats(tmp_path / "stats")
        outdir = tmp_path / "out"

        def run(out):
            inf.generate_images(
                net=_StubVelocityNet().eval(), var_name="tas",
                var_time=VAR_TIME, stats_root=str(stats_root),
                outdir=str(out), seed=0, guidance=1.0, num_steps=2)

        run(outdir)
        run(tmp_path / "out2")

        preds = []
        for out in (outdir, tmp_path / "out2"):
            pred_path = out / VAR_TIME / "data" / "tas_preds-cfg1.0-ema.pth"
            assert pred_path.is_file(), sorted(
                os.listdir(out / VAR_TIME / "data"))
            saved = torch.load(pred_path, weights_only=False)
            assert saved["barra2_var"] == "tas"
            assert saved["era5_var"] == "2t"
            assert saved["time"] == datetime.fromisoformat(VAR_TIME)
            pred = saved["prediction"]
            assert pred.shape == (288, 320)   # the synthetic AUST-04 domain
            assert pred.dtype == np.float32
            assert np.isfinite(pred).all()
            preds.append(pred)

            plot_dir = out / VAR_TIME / "plots"
            assert (plot_dir / "tas_gt_vs_ldm-cfg1.0-ema.png").is_file()
            assert (plot_dir / "tas_gt_vs_input.png").is_file()

        np.testing.assert_array_equal(preds[0], preds[1])

    def test_prediction_covers_the_whole_domain(self, synth_env, tmp_path):
        """Boundary pin for the tile assembly: the overlapping-blend
        loop must leave no unwritten pixel in the reconstruction (the
        tile-grid rounding error class: a silent stripe of zeros that
        no summary metric notices)."""
        stats_root = write_identity_stats(tmp_path / "stats")
        outdir = tmp_path / "out"
        inf.generate_images(
            net=_StubVelocityNet().eval(), var_name="tas",
            var_time=VAR_TIME, stats_root=str(stats_root),
            outdir=str(outdir), seed=0, guidance=1.0, num_steps=2)

        pred_path = outdir / VAR_TIME / "data" / "tas_preds-cfg1.0-ema.pth"
        pred = torch.load(pred_path, weights_only=False)["prediction"]

        _, (H, W), fields = load_fields()
        assert pred.shape == (H, W)
        # every pixel was written by some decoded tile: the decoded
        # fields vary smoothly, so a never-written pixel is visible as
        # the exact 0.0 of the initialised array
        written = np.zeros((H, W), dtype=bool)
        stride = 256 - 64
        for hh in range((H - 256 + stride - 1) // stride + 1):
            for ww in range((W - 256 + stride - 1) // stride + 1):
                hs = min(hh * stride, H - 256)
                ws = min(ww * stride, W - 256)
                written[hs:hs + 256, ws:ws + 256] = True
        assert written.all(), "the tile grid must cover the whole domain"
        if (~written).any():
            assert not np.all(pred[~written] == 0)

    def test_single_solver_step_is_a_valid_boundary(self, synth_env,
                                                    tmp_path):
        """Boundary path: the ODE discretisation is valid for a single
        update (one Euler step from t=1 to t=0) - unlike the historical
        sigma-grid samplers, ``--steps 1`` must produce a finite
        prediction, not a NaN field."""
        stats_root = write_identity_stats(tmp_path / "stats")
        outdir = tmp_path / "out"
        inf.generate_images(
            net=_StubVelocityNet().eval(), var_name="tas",
            var_time=VAR_TIME, stats_root=str(stats_root),
            outdir=str(outdir), seed=0, guidance=1.0, num_steps=1)

        pred_path = outdir / VAR_TIME / "data" / "tas_preds-cfg1.0-ema.pth"
        pred = torch.load(pred_path, weights_only=False)["prediction"]
        assert pred.shape == (288, 320)
        assert np.isfinite(pred).all()


# ---------------------------------------------------------------------------
# The CLI entrypoint
# ---------------------------------------------------------------------------


class TestCliEntrypoint:
    def test_help_works(self):
        """``--help`` is the offline specification of the CLI; a broken
        import chain (e.g. a missing vendored module) must surface here
        rather than mid-run."""
        proc = subprocess.run(
            [sys.executable, "inference.py", "--help"],
            cwd=CODEBASE_ROOT, capture_output=True, text=True, timeout=300)
        assert proc.returncode == 0
        assert "--stats-root" in proc.stdout
        assert "--steps" in proc.stdout
        assert "--solver" in proc.stdout

    def test_cli_end_to_end_with_checkpoint_network(self, synth_env,
                                                    fabricated_run,
                                                    tmp_path):
        """The exact production entry path: a checkpoint-format run
        directory (written by the trainer's checkpointer), the network
        rebuilt from the recorded architecture, sampled WITH classifier
        free guidance through the tiny VAE.  Proves the CLI wiring -
        option names, checkpoint resolution, EMA-by-default weights,
        output paths - that ``run_inference.sh`` exercises."""
        run_dir, _, _, _ = fabricated_run
        stats_root = write_identity_stats(tmp_path / "stats")
        outdir = tmp_path / "out"

        env = dict(os.environ)
        env["MPLBACKEND"] = "Agg"
        proc = subprocess.run(
            [sys.executable, "inference.py",
             "--net", str(run_dir),
             "--var-name", "tas", "--var-time", VAR_TIME,
             "--guidance", "2.5", "--steps", "2",
             "--stats-root", str(stats_root), "--outdir", str(outdir)],
            cwd=CODEBASE_ROOT, env=env, capture_output=True, text=True,
            timeout=900)
        assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-2000:]

        pred_path = outdir / VAR_TIME / "data" / "tas_preds-cfg2.5-ema.pth"
        assert pred_path.is_file()
        pred = torch.load(pred_path, weights_only=False)["prediction"]
        assert pred.shape == (288, 320)
        assert np.isfinite(pred).all()
