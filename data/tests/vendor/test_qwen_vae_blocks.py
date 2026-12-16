"""Unit tests for the ported VAE building blocks (random tiny weights).

Defect risks covered here:
* Each block is a hand-ported tensor manipulation (views, permutes, padding,
  frame folding).  The full-model tests would only show a blurry picture if
  one of these was wrong; these tests pin each block against an independent
  mathematical reference computed with plain tensor ops, so a bad permute or
  an off-by-one pad is pinpointed to the exact block.
* The blocks must hard-reject multi-frame inputs: silently processing T>1
  through the folded-frame convolutions would either crash obscurely deep in
  F.pad or, worse, reinterpret the tensor.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from optimal_codec_qwen_vae.qwen_vae.blocks import (
    AttentionBlock,
    AvgDown3D,
    DupUp3D,
    ImageCausalConv3d,
    MidBlock,
    Resample,
    ResidualBlock,
    ResidualDownBlock,
    ResidualUpBlock,
    RMSNorm,
)


def _x5(b, c, h, w, t=1):
    return torch.randn(b, c, t, h, w)


class TestRMSNorm:
    def test_matches_manual_l2_math(self):
        """RMSNorm = x / ||x||_2 (channel axis) * sqrt(dim) * gamma.
        Verified against a hand computation in float64 to catch subtle
        eps/dim mistakes (F.normalize's default eps is 1e-12)."""
        torch.manual_seed(0)
        norm = RMSNorm(6, images=False).double()
        x = torch.randn(2, 6, 1, 4, 4, dtype=torch.float64)
        out = norm(x)
        manual = (x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)
                  * math.sqrt(6) * norm.gamma)
        assert torch.allclose(out, manual, atol=1e-12)

    def test_gamma_shapes_match_checkpoint_flavors(self):
        """The two gamma shape flavors -- (dim,1,1) for 4-D activations and
        (dim,1,1,1) for 5-D -- must match the checkpoint's parameter shapes,
        or load_state_dict would report size mismatches."""
        assert tuple(RMSNorm(8).gamma.shape) == (8, 1, 1)  # attention flavor
        assert tuple(RMSNorm(8, images=False).gamma.shape) == (8, 1, 1, 1)
        assert RMSNorm(8).bias == 0.0  # no bias parameter, as released

    def test_half_precision_upcasts_normalize(self):
        """For fp16/bf16 inputs the L2 normalization must run in float32
        (the reference's numerical-stability path) and cast back; a broken
        dtype path would either crash or exceed bf16's ~0.4% error band."""
        import copy

        torch.manual_seed(1)
        x32 = torch.randn(1, 8, 1, 4, 4)
        norm32 = RMSNorm(8, images=False).eval()
        norm_bf16 = copy.deepcopy(norm32).to(torch.bfloat16).eval()
        out32 = norm32(x32)
        out16 = norm_bf16(x32.bfloat16())
        assert out16.dtype == torch.bfloat16
        assert torch.allclose(out16.float(), out32, atol=2e-2)


class TestImageCausalConv3d:
    def test_equivalent_to_padded_conv2d(self):
        """The folded-frame conv must equal F.conv2d with the declared
        (symmetric) padding -- the single most important numeric identity of
        the port, since every convolution in the model goes through it."""
        torch.manual_seed(2)
        conv = ImageCausalConv3d(3, 5, 3, padding=1)
        x = torch.randn(1, 3, 1, 8, 8)
        out = conv(x)
        ref = F.conv2d(
            x.squeeze(2), conv.weight, conv.bias,
            stride=conv.stride, padding=(1, 1),
        ).unsqueeze(2)
        assert torch.allclose(out, ref, atol=1e-6)

    def test_parameter_layout_is_conv2d(self):
        """The checkpoint stores plain conv2d weights (out,in,kH,kW); the
        module must not reorder or reshape them."""
        conv = ImageCausalConv3d(4, 6, 3, padding=1)
        assert tuple(conv.weight.shape) == (6, 4, 3, 3)
        assert tuple(conv.bias.shape) == (6,)

    def test_rejects_multi_frame(self):
        conv = ImageCausalConv3d(3, 3, 3, padding=1)
        with pytest.raises(ValueError, match="single frame|one frame"):
            conv(torch.randn(1, 3, 2, 8, 8))


class TestAvgDown3D:
    def test_spatial_only_factor_is_2x2_mean(self):
        """With factor_t=1, factor_s=2 and in==out, every output channel is
        the mean of one input channel over each 2x2 block -- checkable
        against a direct block mean."""
        torch.manual_seed(3)
        down = AvgDown3D(4, 4, factor_t=1, factor_s=2)
        x = _x5(1, 4, 8, 8)
        out = down(x)
        assert tuple(out.shape) == (1, 4, 1, 4, 4)
        blk = x[0, 0, 0, :2, :2]
        assert torch.allclose(out[0, 0, 0, 0, 0], blk.mean(), atol=1e-6)

    def test_channel_regrouping_matches_manual_mean(self):
        """With in=4, out=8: 16 grouped inputs -> 8 outputs each averaging 2
        entries; verify against explicit indexing to pin the exact
        regrouping order (a wrong permute silently swaps channel groups)."""
        torch.manual_seed(4)
        down = AvgDown3D(4, 8, factor_t=1, factor_s=2)
        x = _x5(1, 4, 4, 4)
        out = down(x)
        assert tuple(out.shape) == (1, 8, 1, 2, 2)
        g = (x.view(1, 4, 1, 1, 2, 2, 2, 2)
             .permute(0, 1, 3, 5, 7, 2, 4, 6)
             .reshape(1, 4 * 4, 1, 2, 2))
        for j in (0, 3, 7):
            manual = (g[0, 2 * j] + g[0, 2 * j + 1]) / 2
            assert torch.allclose(out[0, j, 0], manual, atol=1e-6), j

    def test_temporal_factor_zero_pads_single_frame(self):
        """factor_t=2 on a single frame must pad ONE zero frame and average,
        halving the signal -- a quirky but load-bearing behaviour of the
        reference shortcut (the parity with the reference depends on it)."""
        down = AvgDown3D(2, 2, factor_t=2, factor_s=1)
        x = torch.ones(1, 2, 1, 4, 4)
        out = down(x)
        assert torch.allclose(out, torch.full_like(out, 0.5))
        assert tuple(out.shape) == (1, 2, 1, 4, 4)

    def test_invalid_channel_ratio_raises(self):
        with pytest.raises(ValueError, match="divisible"):
            AvgDown3D(3, 5, factor_t=1, factor_s=2)


class TestDupUp3D:
    def test_spatial_duplication_doubles_resolution(self):
        """factor_s=2, factor_t=1 duplicates each pixel into a 2x2 block
        (nearest-style upsample of the shortcut path)."""
        up = DupUp3D(2, 2, factor_t=1, factor_s=2)
        x = torch.arange(8, dtype=torch.float32).reshape(1, 2, 1, 2, 2)
        out = up(x, first_chunk=True)
        assert tuple(out.shape) == (1, 2, 1, 4, 4)
        assert out[0, 0, 0, 0, 0] == x[0, 0, 0, 0, 0]
        assert out[0, 0, 0, 0, 1] == x[0, 0, 0, 0, 0]  # duplicated right
        assert out[0, 0, 0, 1, 0] == x[0, 0, 0, 0, 0]  # duplicated down

    def test_first_chunk_drops_duplicated_frame(self):
        """factor_t=2 duplicates the single frame to T=2; first_chunk=True
        must drop the FIRST frame, restoring T=1.  Losing this detail would
        add a spurious frame axis in the decoder shortcut and crash the
        residual add."""
        up = DupUp3D(2, 2, factor_t=2, factor_s=2)
        x = torch.randn(1, 2, 1, 2, 2)
        out_first = up(x, first_chunk=True)
        out_full = up(x, first_chunk=False)
        assert tuple(out_first.shape) == (1, 2, 1, 4, 4)
        assert tuple(out_full.shape) == (1, 2, 2, 4, 4)
        # The kept frame must be the SECOND (duplicated) one.
        assert torch.equal(out_first[:, :, 0], out_full[:, :, 1])


class TestResample:
    def test_downsample_halves_and_pads_bottom_right(self):
        """The downsampler pads (right, bottom) asymmetrically and convolves
        with stride 2.  Output shape must be exactly H//2: a symmetric pad
        would give (H+1)//2 for odd inputs and misalign with the shortcut
        path's H//2 view."""
        torch.manual_seed(5)
        res = Resample(6, mode="downsample2d")
        out = res(_x5(1, 6, 7, 7))
        assert tuple(out.shape) == (1, 6, 1, 3, 3)

    def test_upsample_doubles_with_declared_out_dim(self):
        """The decoder's up blocks construct Resample with
        upsample_out_dim=out_dim (not the dim//2 default); a port that
        dropped that argument would produce half the channels and crash the
        residual add."""
        res = Resample(8, mode="upsample2d", upsample_out_dim=8)
        out = res(_x5(1, 8, 4, 4))
        assert tuple(out.shape) == (1, 8, 1, 8, 8)

    def test_3d_mode_aliases_2d_behaviour(self):
        """For single-frame inputs the *3d modes are numerically identical
        to the *2d modes (the temporal conv is never invoked) -- the core
        simplification of this port.  Two freshly-built modules with the
        same seed must produce identical outputs; the 3d one must also
        report the vestigial time_conv parameter shapes."""
        torch.manual_seed(6)
        res2d = Resample(8, mode="upsample2d", upsample_out_dim=8)
        torch.manual_seed(6)
        res3d = Resample(8, mode="upsample3d", upsample_out_dim=8)
        x = _x5(1, 8, 4, 4)
        assert torch.equal(res2d(x), res3d(x))
        assert res3d.unused_reference_params == {
            "time_conv.weight": (16, 8, 1, 1),
            "time_conv.bias": (16,),
        }

        torch.manual_seed(7)
        d2 = Resample(8, mode="downsample2d")
        torch.manual_seed(7)
        d3 = Resample(8, mode="downsample3d")
        assert torch.equal(d2(x), d3(x))
        assert d3.unused_reference_params == {
            "time_conv.weight": (8, 8, 1, 1),
            "time_conv.bias": (8,),
        }

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError, match="mode"):
            Resample(8, mode="bilinear")


class TestResidualBlock:
    def test_identity_when_main_path_zero(self):
        """With conv1/conv2 weights zeroed and the shortcut identity
        (in_dim == out_dim), the block output is exactly its input: pins the
        residual wiring (main path zero => output == shortcut output)."""
        blk = ResidualBlock(8, 8).eval()
        torch.nn.init.zeros_(blk.conv1.weight)
        torch.nn.init.zeros_(blk.conv1.bias)
        torch.nn.init.zeros_(blk.conv2.weight)
        torch.nn.init.zeros_(blk.conv2.bias)
        x = _x5(1, 8, 8, 8)
        assert torch.allclose(blk(x), x, atol=1e-6)

    def test_channel_change_uses_conv_shortcut(self):
        """in_dim != out_dim must build a 1x1 conv shortcut; output channels
        must equal out_dim."""
        blk = ResidualBlock(4, 8).eval()
        assert isinstance(blk.conv_shortcut, ImageCausalConv3d)
        out = blk(_x5(1, 4, 8, 8))
        assert tuple(out.shape) == (1, 8, 1, 8, 8)


class TestAttentionBlock:
    def test_zero_projection_gives_identity(self):
        """With the output projection zeroed the block is the identity map.
        This pins the residual wiring and the shape juggling around the
        attention call: any wrong permute/view would break the equality."""
        attn = AttentionBlock(8).eval()
        torch.nn.init.zeros_(attn.proj.weight)
        torch.nn.init.zeros_(attn.proj.bias)
        x = _x5(1, 8, 4, 5)
        assert torch.allclose(attn(x), x, atol=1e-6)

    def test_output_shape_preserved(self):
        attn = AttentionBlock(6).eval()
        out = attn(_x5(2, 6, 4, 4))
        assert tuple(out.shape) == (2, 6, 1, 4, 4)


class TestMidAndLevelBlocks:
    def test_mid_block_layout(self):
        """The released mid block is resnet -> attention -> resnet; the
        module list lengths pin that exact sandwich."""
        mid = MidBlock(8)
        assert len(mid.resnets) == 2
        assert len(mid.attentions) == 1
        out = mid(_x5(1, 8, 4, 4))
        assert tuple(out.shape) == (1, 8, 1, 4, 4)

    def test_down_block_adds_averaged_shortcut(self):
        """ResidualDownBlock output = main path + AvgDown3D(input).
        Zeroing the main path must leave exactly the shortcut: verifies the
        shortcut is taken from the block INPUT, not the post-conv features
        (an easy porting mistake)."""
        torch.manual_seed(8)
        blk = ResidualDownBlock(4, 4, dropout=0.0, num_res_blocks=1,
                                down_flag=True).eval()
        for res in blk.resnets:
            torch.nn.init.zeros_(res.conv1.weight)
            torch.nn.init.zeros_(res.conv1.bias)
            torch.nn.init.zeros_(res.conv2.weight)
            torch.nn.init.zeros_(res.conv2.bias)
        torch.nn.init.zeros_(blk.downsampler.resample[1].weight)
        torch.nn.init.zeros_(blk.downsampler.resample[1].bias)
        x = _x5(1, 4, 8, 8)
        out = blk(x)
        manual = blk.avg_shortcut(x)
        assert torch.allclose(out, manual, atol=1e-5)
        assert tuple(out.shape) == (1, 4, 1, 4, 4)

    def test_up_block_adds_dup_shortcut_of_input(self):
        """ResidualUpBlock output = main path + DupUp3D(input, first_chunk);
        zeroing the main path isolates the shortcut (which takes the block
        input, pre-resnets)."""
        torch.manual_seed(9)
        blk = ResidualUpBlock(4, 4, num_res_blocks=1, up_flag=True).eval()
        for res in blk.resnets:
            torch.nn.init.zeros_(res.conv1.weight)
            torch.nn.init.zeros_(res.conv1.bias)
            torch.nn.init.zeros_(res.conv2.weight)
            torch.nn.init.zeros_(res.conv2.bias)
        torch.nn.init.zeros_(blk.upsampler.resample[1].weight)
        torch.nn.init.zeros_(blk.upsampler.resample[1].bias)
        x = _x5(1, 4, 4, 4)
        out = blk(x, first_chunk=True)
        manual = blk.avg_shortcut(x, first_chunk=True)
        assert torch.allclose(out, manual, atol=1e-5)
        assert tuple(out.shape) == (1, 4, 1, 8, 8)

    def test_up_block_without_upsample_keeps_resolution(self):
        """The last decoder level has up_flag=False: no upsampler, no
        shortcut -- pure residual channel mixing.  Losing the up_flag
        condition would add a 16x-too-large output."""
        blk = ResidualUpBlock(4, 8, num_res_blocks=1, up_flag=False).eval()
        assert blk.upsampler is None and blk.avg_shortcut is None
        out = blk(_x5(1, 4, 4, 4))
        assert tuple(out.shape) == (1, 8, 1, 4, 4)
