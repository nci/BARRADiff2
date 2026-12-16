"""Tests for the core DiT model (src/dit/dit.py).

Every test's docstring names the defect risk it mitigates. The model is a
faithful adaptation of the reference architecture, so the tests pin the
invariants the architecture promises (per-sample attention isolation,
adaLN semantics, RoPE math) plus the from-scratch initialisation contract
that the training stability of the library rests on.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from models.dit.dit import (
    Block,
    DiT,
    DiTConfig,
    LastLayer,
    MLPEmbedder,
    ModeModulation,
    QKNorm,
    RMSNorm,
    layernorm_modulation,
    packed_attention,
    rmsnorm_rope,
    rope,
    rope_embed,
    timestep_embedding,
)
from models.dit.packing import grid_ids, pack


def _small_config(**overrides) -> DiTConfig:
    """hidden 64, 4 heads of width 16, axes (4, 4, 4, 4)."""
    defaults = dict(
        image_channels=3,
        cond_channels=3,
        hidden=64,
        heads=4,
        depth=2,
        depth_single=2,
        mlp_ratio=2.0,
        axes_dim=(4, 4, 4, 4),
    )
    defaults.update(overrides)
    return DiTConfig(**defaults)


def _packed_batch(batch: int, tokens: int, channels: int, seed: int = 0,
                  with_cond: bool = True, t: float = 0.5):
    """A uniform pack of `batch` samples with `tokens` tokens per mode."""
    g = torch.Generator().manual_seed(seed)
    ids = grid_ids(1, tokens).float()
    samples = []
    for _ in range(batch):
        cond = (torch.randn(tokens, channels, generator=g), ids) if with_cond else None
        image = (torch.randn(tokens, channels, generator=g), ids)
        samples.append([cond, image])
    packed = pack(samples)
    packed.timesteps["image"].fill_(t)
    return packed


class TestDiTConfig:
    def test_reference_constants_shape_the_contract(self):
        """Defect risk: the config must be able to express the reference
        model exactly (width 3072, 24 heads, 4x32 rope axes) - a config
        that cannot reproduce the reference geometry would already have
        drifted architecturally."""
        cfg = DiTConfig(image_channels=128, cond_channels=128, hidden=3072,
                        heads=24, depth=5, depth_single=28, axes_dim=(32, 32, 32, 32))
        assert cfg.hidden // cfg.heads == 128
        assert sum(cfg.axes_dim) == 128

    @pytest.mark.parametrize("bad", [
        dict(hidden=63, heads=4),                       # hidden % heads
        dict(axes_dim=(4, 4, 4)),                       # sum != head width
        dict(axes_dim=(3, 5, 4, 4)),                    # odd axis width
        dict(depth=0), dict(depth_single=-1), dict(heads=0),
        dict(image_channels=0), dict(cond_channels=-2),
        dict(mlp_ratio=0), dict(theta=1.0), dict(time_embed_dim=255),
    ])
    def test_invalid_configs_fail_loudly(self, bad):
        """Failure paths: each constraint guards a silent-failure mode -
        e.g. axes not summing to the head width would make RoPE rotate a
        different number of q/k channels than exist (silent garbage)."""
        with pytest.raises(ValueError):
            _small_config(**bad)

    def test_bool_ints_are_rejected(self):
        """Failure path: bool is an int subclass; depth=True would
        otherwise pass `depth > 0` and build a 1-block model."""
        with pytest.raises(ValueError):
            _small_config(depth=True)


class TestTimestepEmbedding:
    def test_matches_manual_formula(self):
        """Defect risk: the embedding feeds every modulation; a wrong
        frequency scale (e.g. forgetting the 1000x diffusion-step scaling)
        changes what the time vector can express and silently degrades
        conditioning. Compare against an independent derivation."""
        t = torch.tensor([0.0, 0.37, 1.0])
        dim = 8
        emb = timestep_embedding(t, dim=dim, max_period=10000)
        half = dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half) / half)
        for i, ti in enumerate(t):
            args = 1000.0 * ti * freqs
            expected = torch.cat([torch.cos(args), torch.sin(args)])
            assert torch.allclose(emb[i], expected, atol=1e-6)

    def test_zero_time_is_cos_half_ones(self):
        """Boundary: t=0 (pure data) must be a valid, finite embedding -
        it is the conditioning of the final ODE step and of clean
        conditioning tokens."""
        emb = timestep_embedding(torch.zeros(1), dim=16)
        assert torch.allclose(emb[0, :8], torch.ones(8))
        assert torch.allclose(emb[0, 8:], torch.zeros(8))

    def test_dtype_follows_input(self):
        """Defect risk: a float64 training loop must not silently lose
        precision (or crash on a cast) in the time path."""
        emb64 = timestep_embedding(torch.full((2,), 0.5, dtype=torch.float64))
        assert emb64.dtype == torch.float64
        emb32 = timestep_embedding(torch.full((2,), 0.5))
        assert emb32.dtype == torch.float32


class TestRope:
    def test_rotation_matrices_are_orthogonal(self):
        """Defect risk: RoPE only implements *relative* positions if every
        matrix is a true rotation; a wrong sign/stack order gives an
        anisotropic transform that still 'runs' but breaks the relative-
        position property attention relies on."""
        pos = torch.tensor([0.0, 1.7, -3.0])
        mats = rope(pos, dim=8, theta=10000.0)
        assert mats.shape == (3, 4, 2, 2)
        eye = torch.eye(2).expand(3, 4, 2, 2)
        gt = mats @ mats.transpose(-1, -2)
        assert torch.allclose(gt, eye, atol=1e-5)

    def test_zero_position_is_identity(self):
        mats = rope(torch.zeros(2), dim=6, theta=10000.0)
        for i in range(2):
            for j in range(3):
                assert torch.allclose(mats[i, j], torch.eye(2), atol=0)

    def test_pairwise_rotation_matches_complex_form(self):
        """Oracle: RoPE on a pair (x0, x1) must equal complex
        multiplication by exp(i * pos / theta^(2i/d)) - the defining
        property, derived independently here."""
        d, theta = 8, 10000.0
        pos = torch.tensor([2.0])
        x = torch.randn(d)
        mats = rope(pos, dim=d, theta=theta)[0]           # (d/2, 2, 2)
        rotated = torch.stack([
            mats[:, 0, 0] * x[0::2] + mats[:, 0, 1] * x[1::2],
            mats[:, 1, 0] * x[0::2] + mats[:, 1, 1] * x[1::2],
        ], dim=-1).reshape(d)
        scale = torch.arange(0, d, 2, dtype=torch.float64) / d
        angle = 2.0 / (theta**scale)
        z = torch.complex(x[0::2].double(), x[1::2].double())
        w = z * torch.exp(1j * angle)
        expected = torch.stack([w.real, w.imag], dim=-1).reshape(d)
        assert torch.allclose(rotated.double(), expected, atol=1e-4)

    def test_rope_embed_shape(self):
        """Defect risk: the pair axis must sum axes_dim to exactly half
        the head width, or q/k rotation would cover the wrong channel
        count (checked at config time; verified numerically here)."""
        ids = grid_ids(2, 3).float()[None]                # (1, 6, 4)
        emb = rope_embed(ids, (4, 4, 4, 4), 10000.0)
        assert emb.shape == (1, 1, 6, 8, 2, 2)            # head width 16 -> 8 pairs

    def test_negative_stream_ids_are_valid_positions(self):
        """Boundary: conditioning tokens use a negative axis-3 id (the
        reference's way to tag reference streams); rope must accept it -
        cos is even, sin is odd, everything stays finite and orthogonal."""
        ids = torch.tensor([[[0.0, 0.0, 0.0, -1.0], [0.0, 1.0, 2.0, -1.0]]])
        emb = rope_embed(ids, (4, 4, 4, 4), 10000.0)
        assert torch.isfinite(emb).all()
        mats = emb[0, 0]
        gt = mats @ mats.transpose(-1, -2)
        assert torch.allclose(gt, torch.eye(2).expand_as(gt), atol=1e-5)


class TestRMSNormRope:
    def test_output_rms_is_the_scale(self):
        """Defect risk: QK-RMSNorm is what bounds attention logits for
        arbitrary inputs; if the fused normalisation misapplied the scale
        (e.g. before the rsqrt), logits would blow up with depth and
        training would destabilise - the exact failure this component
        exists to prevent."""
        x = torch.randn(1, 3, 5, 16) * 7.0
        scale = torch.ones(16)
        freqs = rope_embed(torch.zeros(1, 5, 4), (4, 4, 4, 4), 10000.0)
        out = rmsnorm_rope(x, scale, freqs)
        assert out.shape == x.shape
        rms = out.float().pow(2).mean(-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)
        out2 = rmsnorm_rope(x, torch.full((16,), 2.0), freqs)
        assert torch.allclose(out2.float().pow(2).mean(-1).sqrt(), torch.full_like(rms, 2.0), atol=1e-3)

    def test_rotation_preserves_pair_norms(self):
        x = torch.randn(1, 2, 4, 16)
        ids = torch.randn(1, 4, 4)  # arbitrary (incl. negative) positions
        freqs = rope_embed(ids, (4, 4, 4, 4), 10000.0)
        out = rmsnorm_rope(x, torch.ones(16), freqs)
        pair_sq = (out[..., 0::2] ** 2 + out[..., 1::2] ** 2)
        x_n = x * x.float().pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
        in_pair_sq = (x_n[..., 0::2] ** 2 + x_n[..., 1::2] ** 2)
        assert torch.allclose(pair_sq, in_pair_sq, atol=1e-4)

    def test_zero_positions_leave_pairs_unrotated(self):
        """Boundary: at position 0 everywhere, rmsnorm_rope must reduce to
        the plain RMS norm (identity rotation)."""
        x = torch.randn(1, 1, 3, 16)
        freqs = rope_embed(torch.zeros(1, 3, 4), (4, 4, 4, 4), 10000.0)
        out = rmsnorm_rope(x, torch.ones(16), freqs)
        expected = x * x.float().pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
        assert torch.allclose(out, expected.to(out.dtype), atol=1e-5)


class TestPackedAttention:
    def _manual(self, q, k, v, bounds):
        """Independent oracle: per-sample SDPA assembled by hand."""
        _, heads, _, dim = q.shape
        out = torch.zeros(q.shape[2], heads * dim, dtype=q.dtype)
        for s, e in bounds:
            if s == e:
                continue
            chunk = F.scaled_dot_product_attention(q[:, :, s:e], k[:, :, s:e], v[:, :, s:e])
            out[s:e] = chunk[0].transpose(0, 1).reshape(e - s, heads * dim)
        return out

    def test_uniform_bounds_fast_path_matches_oracle(self):
        """Defect risk: the batched fast path must be *numerically the
        same attention*, not an approximation - a reshape/permute slip
        would silently mix samples or scramble head order while shapes
        stay valid. The oracle loops per sample."""
        g = torch.Generator().manual_seed(0)
        q, k, v = (torch.randn(1, 4, 12, 16, generator=g) for _ in range(3))
        bounds = [(0, 4), (4, 8), (8, 12)]
        out = packed_attention(q, k, v, bounds)
        assert torch.allclose(out, self._manual(q, k, v, bounds), atol=1e-6)

    def test_ragged_bounds_match_oracle(self):
        """Defect risk: ragged packs (editing-style batches) keep the
        reference loop path; empty slices must be skipped, not attended."""
        g = torch.Generator().manual_seed(1)
        q, k, v = (torch.randn(1, 2, 9, 8, generator=g) for _ in range(3))
        bounds = [(0, 0), (0, 3), (3, 9)]  # sample 0 empty
        out = packed_attention(q, k, v, bounds)
        assert torch.allclose(out, self._manual(q, k, v, bounds), atol=1e-6)

    def test_samples_never_attend_to_each_other(self):
        """The core isolation invariant: perturbing one sample's keys and
        values must not change another sample's output *at all* - a single
        leaked token across the sample boundary would couple training
        examples and quietly corrupt conditioning."""
        g = torch.Generator().manual_seed(2)
        q, k, v = (torch.randn(1, 2, 8, 8, generator=g) for _ in range(3))
        bounds = [(0, 4), (4, 8)]
        out = packed_attention(q, k, v, bounds)
        k2, v2 = k.clone(), v.clone()
        k2[:, :, 4:] += 10.0
        v2[:, :, 4:] *= -3.0
        out2 = packed_attention(q, k2, v2, bounds)
        assert torch.equal(out[:4], out2[:4])

    def test_gradients_flow_through_packed_writes(self):
        """Defect risk: writing attention outputs into a zeros buffer via
        slice assignment is exactly the pattern autograd mishandles
        silently (a detached buffer would give zero grads and a model
        that never learns attention)."""
        q = torch.randn(1, 2, 4, 8, requires_grad=True)
        k = torch.randn(1, 2, 4, 8, requires_grad=True)
        v = torch.randn(1, 2, 4, 8, requires_grad=True)
        out = packed_attention(q, k, v, [(0, 2), (2, 4)])
        out.sum().backward()
        assert q.grad is not None and q.grad.abs().sum() > 0
        assert v.grad is not None and v.grad.abs().sum() > 0


class TestBlocks:
    def test_zero_modulation_makes_block_identity(self):
        """The init contract: with shift = scale = gate = 0 the block must
        be *exactly* x -> x. This is what lets a from-scratch DiT start
        with undegraded gradient paths to every depth; any drift (a
        bias, a missing gate) breaks the whole stability story."""
        block = Block(64, 4, 2.0)
        x = torch.randn(6, 64)
        freqs = rope_embed(grid_ids(1, 6).float()[None], (4, 4, 4, 4), 10000.0)
        zero = torch.zeros(6, 64)
        out = block(x, freqs, [(0, 3), (3, 6)], (zero, zero, zero))
        assert torch.equal(out, x)

    def test_gate_scales_branch_output(self):
        """adaLN semantics: gate multiplies the whole (attention + MLP)
        branch; with a constant nonzero gate the output must move, and
        doubling the gate must double the branch contribution (residual
        arithmetic pinned by hand)."""
        block = Block(64, 4, 2.0)
        x = torch.randn(4, 64)
        freqs = rope_embed(grid_ids(1, 4).float()[None], (4, 4, 4, 4), 10000.0)
        zero = torch.zeros(4, 64)
        gate1 = torch.full((4, 64), 0.3)
        gate2 = torch.full((4, 64), 0.6)
        out1 = block(x, freqs, [(0, 4)], (zero, zero, gate1))
        out2 = block(x, freqs, [(0, 4)], (zero, zero, gate2))
        branch = out2 - x
        assert torch.allclose(out1 - x, branch / 2, atol=1e-5)

    def test_layernorm_modulation_zero_is_plain_layernorm(self):
        x = torch.randn(3, 32)
        out = layernorm_modulation(x, torch.zeros(3, 32), torch.zeros(3, 32))
        assert torch.allclose(out, F.layer_norm(x, (32,), eps=1e-6), atol=1e-6)

    def test_mode_modulation_chunk_order(self):
        """Defect risk: (shift, scale, gate) is a positional contract with
        every block; swapping two chunks would silently swap 'modulate
        before norm' with 'gate the residual' - plausible-looking but a
        different (unstable) model."""
        mod = ModeModulation(8)
        mod.lin.weight.data.zero_()
        mod.lin.weight.data[0, 0] = 1.0        # shift[0]   <- silu(v)[0]
        mod.lin.weight.data[9, 1] = 2.0        # scale[1]   <- 2*silu(v)[1]   (col 8+1)
        mod.lin.weight.data[18, 2] = 3.0       # gate[2]    <- 3*silu(v)[2]   (col 16+2)
        shift, scale, gate = mod(torch.eye(8))
        assert torch.allclose(shift[:, 0], F.silu(torch.eye(8))[:, 0])
        assert torch.allclose(scale[:, 1], 2 * F.silu(torch.eye(8))[:, 1])
        assert torch.allclose(gate[:, 2], 3 * F.silu(torch.eye(8))[:, 2])


class TestDiTInit:
    def test_fresh_model_predicts_exactly_zero_velocity(self):
        """The init contract: the network must start as the optimal
        constant velocity predictor v = 0 (minimum-MSE constant under
        ||v - (eps - x0)||^2). A nonzero random start both inflates the
        initial loss and injects uncontrolled magnitude into the first
        optimiser steps - the root cause this init eliminates."""
        dit = DiT(_small_config())
        packed = _packed_batch(2, 5, 3, seed=3)
        out = dit(packed)
        assert out.shape == packed.data["image"].shape
        assert torch.count_nonzero(out) == 0

    def test_modulation_weights_start_at_zero(self):
        dit = DiT(_small_config())
        for name, p in dit.named_parameters():
            if "modulations" in name or "adaLN_modulation" in name:
                assert torch.count_nonzero(p) == 0, name

    def test_reset_parameters_rezeroes_after_perturbation(self):
        """Defect risk: reset_parameters must be a true re-initialisation
        (used by tests and fine-tuning flows); if it only ran at __init__,
        a second call would silently leave the old (trained/perturbed)
        weights in place."""
        dit = DiT(_small_config())
        for p in dit.parameters():
            p.data.add_(0.5)
        dit.reset_parameters()
        for name, p in dit.named_parameters():
            if "modulations" in name or "adaLN_modulation" in name or name.endswith("final_layer.image.linear.weight"):
                assert torch.count_nonzero(p) == 0, name

    def test_gradient_cascade_at_init(self):
        """The designed zero-init cascade: at step 0 only the final output
        projection has a nonzero gradient (everything upstream is gated by
        the zero weights); the gates and modulations then open within a
        few steps. If *nothing* had gradient, the model could never
        leave v = 0 - this test pins that the cascade starts."""
        dit = DiT(_small_config())
        packed = _packed_batch(2, 4, 3, seed=4)
        dit(packed).sum().backward()
        nonzero = {n for n, p in dit.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
        assert nonzero == {"final_layer.image.linear.weight"}
        # after one manual step of the final projection, gradients must
        # reach the final adaLN modulation (the cascade opens).
        with torch.no_grad():
            dit.final_layer["image"].linear.weight.normal_(0.0, 0.02)
        dit.zero_grad(set_to_none=True)
        dit(packed).sum().backward()
        nonzero = {n for n, p in dit.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
        assert "final_layer.image.adaLN_modulation.1.weight" in nonzero
        assert any("single_stream_modulations" in n for n in nonzero)


class TestDiTForward:
    def test_output_shape_and_dtype(self):
        """Defect risk: outputs must be image tokens in data["image"]
        layout (shape [N_image, C_image]) and in the input dtype - a
        silent dtype promotion would corrupt the velocity contract for
        float64 or bf16 callers. Sample-major output order is pinned by
        the per-sample isolation test below."""
        for dtype in (torch.float32, torch.float64):
            dit = DiT(_small_config()).to(dtype)
            packed = _packed_batch(3, 5, 3, seed=5)
            packed.data["image"] = packed.data["image"].to(dtype)
            packed.data["image_cond"] = packed.data["image_cond"].to(dtype)
            packed.timesteps["image"] = packed.timesteps["image"].to(dtype)
            packed.timesteps["image_cond"] = packed.timesteps["image_cond"].to(dtype)
            out = dit(packed)
            assert out.shape == packed.data["image"].shape
            assert out.dtype == dtype

    def test_per_sample_isolation_end_to_end(self):
        """End-to-end isolation: batch composition must not change any
        sample's output (per-sample attention + per-token modulation).
        A leak would make training results depend on batch order - a
        corruption no shape check can catch."""
        dit = DiT(_small_config())
        with torch.no_grad():
            for name, p in dit.named_parameters():  # un-zero the cascade so the test is sensitive
                if p.ndim == 2 and ("modulations" in name or "adaLN_modulation" in name or "linear" in name):
                    p.normal_(0.0, 0.05)
        g = torch.Generator().manual_seed(6)
        ids = grid_ids(1, 4).float()
        s0 = [(torch.randn(4, 3, generator=g), ids), (torch.randn(4, 3, generator=g), ids)]
        s1 = [(torch.randn(4, 3, generator=g), ids), (torch.randn(4, 3, generator=g), ids)]
        p0 = pack([s0]); p0.timesteps["image"].fill_(0.4)
        p01 = pack([s0, s1]); p01.timesteps["image"].fill_(0.4)
        p1_changed = pack([s0, [(torch.randn(4, 3, generator=g), ids), (torch.randn(4, 3, generator=g), ids)]])
        p1_changed.timesteps["image"].fill_(0.4)
        with torch.no_grad():
            out0, out01, out_changed = dit(p0), dit(p01), dit(p1_changed)
        assert torch.allclose(out0, out01[:4], atol=1e-5)
        assert torch.allclose(out01[:4], out_changed[:4], atol=1e-5)
        assert not torch.allclose(out01[4:], out_changed[4:], atol=1e-4)

    def test_conditioning_and_timestep_actually_condition(self):
        """Defect risk: a wiring bug (e.g. embedding image_cond tokens but
        dropping them from the single stream, or ignoring timesteps)
        yields a model that trains but samples nonsense - the exact class
        of bug the distribution-level training test is too coarse to
        localise."""
        dit = DiT(_small_config())
        with torch.no_grad():
            for name, p in dit.named_parameters():
                if p.ndim == 2:
                    p.normal_(0.0, 0.05)
        packed = _packed_batch(2, 4, 3, seed=7)
        with torch.no_grad():
            base = dit(packed)
            packed.data["image_cond"] = packed.data["image_cond"] * -1.0
            flipped = dit(packed)
            packed.data["image_cond"] = packed.data["image_cond"] * -1.0
            packed.timesteps["image"].fill_(0.9)
            other_t = dit(packed)
        assert not torch.allclose(base, flipped, atol=1e-4)
        assert not torch.allclose(base, other_t, atol=1e-4)

    def test_empty_cond_mode_uses_phantom_token(self):
        """Boundary path: conditioning absent for every sample - the pack
        carries zero cond rows, the model must substitute its phantom
        token (projections still run), never attend to it, and still
        produce a full image-velocity output."""
        dit = DiT(_small_config())
        packed = _packed_batch(2, 4, 3, seed=8, with_cond=False)
        out = dit(packed)
        assert out.shape == packed.data["image"].shape
        assert torch.isfinite(out).all()

    def test_ragged_pack_with_partial_cond(self):
        """Boundary path: sample 0 conditioned, sample 1 not - the mode
        indices must keep both samples' image outputs aligned while the
        single stream packs only existing tokens."""
        dit = DiT(_small_config())
        ids = grid_ids(1, 3).float()
        g = torch.Generator().manual_seed(9)
        samples = [
            [(torch.randn(3, 3, generator=g), ids), (torch.randn(3, 3, generator=g), ids)],
            [None, (torch.randn(5, 3, generator=g), grid_ids(1, 5).float())],
        ]
        packed = pack(samples)
        out = dit(packed)
        assert out.shape == (8, 3)
        assert torch.isfinite(out).all()

    def test_flow_map_timestep_ref_contract(self):
        """Defect risk: the flow-map variant's extra timestep input is
        required by, and only by, flow-map models - a mismatched call
        must fail loudly (a silent default would train a different model
        than the one sampled)."""
        dit = DiT(_small_config(), flow_map=True)
        packed = _packed_batch(2, 4, 3, seed=10)
        with pytest.raises(ValueError, match="flow-map"):
            dit(packed)                                    # missing for a flow-map model
        plain = DiT(_small_config())
        with pytest.raises(ValueError, match="flow-map"):
            plain(packed, timesteps_ref=torch.zeros(2))    # given to a plain model

    def test_flow_map_forward_accepts_and_uses_jump_times(self):
        dit = DiT(_small_config(), flow_map=True)
        with torch.no_grad():
            for name, p in dit.named_parameters():
                if p.ndim == 2:
                    p.normal_(0.0, 0.05)
        packed = _packed_batch(2, 4, 3, seed=11)
        with torch.no_grad():
            a = dit(packed, timesteps_ref=torch.tensor([0.2, 0.2]))
            b = dit(packed, timesteps_ref=torch.tensor([0.2, 0.9]))
        assert torch.allclose(a[:4], b[:4], atol=1e-6)   # per-sample jump times
        assert not torch.allclose(a[4:], b[4:], atol=1e-5)
        with pytest.raises(ValueError, match="one entry per sample"):
            dit(packed, timesteps_ref=torch.zeros(3))

    def test_validation_failures(self):
        """Failure paths at the model seam: wrong token width, wrong id
        width, misaligned arrays, inconsistent sample counts and an
        all-empty output mode must all raise - each would otherwise fail
        deep inside a projection with an opaque error (or worse, run)."""
        dit = DiT(_small_config())                     # image/cond channels 3
        packed = _packed_batch(2, 4, 3, seed=12)
        packed.data["image"] = torch.randn(8, 7)       # wrong channels
        with pytest.raises(ValueError, match="channels"):
            dit(packed)

        packed = _packed_batch(2, 4, 3, seed=12)
        packed.ids["image"] = torch.zeros(8, 3)        # wrong id width
        with pytest.raises(ValueError, match="RoPE axes"):
            dit(packed)

        packed = _packed_batch(2, 4, 3, seed=12)
        packed.timesteps["image"] = torch.zeros(7)     # misaligned
        with pytest.raises(ValueError, match="aligned per token"):
            dit(packed)

        packed = _packed_batch(2, 4, 3, seed=12)
        packed.mode_indices["image_cond"] = [(0, 4)]   # inconsistent samples
        with pytest.raises(ValueError, match="every sample"):
            dit(packed)

        packed = _packed_batch(2, 4, 3, seed=12)
        del packed.data["image_cond"]                  # missing mode
        with pytest.raises(KeyError):
            dit(packed)

        empty = pack([[(torch.randn(4, 3), grid_ids(1, 4).float()), None]])
        assert empty.mode_indices["image"] == [(0, 0)]
        with pytest.raises(ValueError, match="output mode"):
            dit(empty)                                     # output mode all-empty

    def test_config_depths_build_the_right_blocks(self):
        """Defect risk: config plumbing - depth/depth_single must actually
        control the stacks (a typo would build the reference depth and OOM
        or crawl in tests)."""
        cfg = _small_config(depth=3, depth_single=5)
        dit = DiT(cfg)
        assert len(dit.single_blocks) == 5
        for m in ("image", "image_cond"):
            assert len(dit.content_mode_blocks[m]) == 3
        assert dit.config is cfg

    def test_state_dict_roundtrip(self):
        """Defect risk: the ModuleDict/ModuleList layout must round-trip
        through state_dict (checkpointing); a name clash between modes
        would silently overwrite one stream's weights with the other's."""
        dit = DiT(_small_config())
        dit2 = DiT(_small_config())
        with torch.no_grad():
            for p in dit.parameters():
                p.add_(0.1)
        dit2.load_state_dict(dit.state_dict())
        packed = _packed_batch(2, 4, 3, seed=13)
        with torch.no_grad():
            assert torch.equal(dit(packed), dit2(packed))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
class TestDiTCuda:
    def test_forward_and_backward_on_cuda(self):
        """Defect risk: device bugs (CPU rope constants, CPU zeros buffers
        in packed attention) only appear under CUDA; the whole forward and
        a backward must stay on-device."""
        device = "cuda"
        dit = DiT(_small_config()).to(device)
        packed = _packed_batch(2, 4, 3, seed=14)
        for m in packed.data:
            packed.data[m] = packed.data[m].to(device)
            packed.ids[m] = packed.ids[m].to(device)
            packed.timesteps[m] = packed.timesteps[m].to(device)
        out = dit(packed)
        assert out.is_cuda
        out.square().mean().backward()
        assert dit.emb_in["image"].weight.grad.is_cuda
