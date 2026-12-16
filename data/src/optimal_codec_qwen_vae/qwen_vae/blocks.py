"""Building blocks of the Qwen-Image-2.1 VAE.

This is a faithful PyTorch-only port of the blocks in
``diffusers/models/autoencoders/autoencoder_kl_qwenimage21.py`` for the
*single-frame image* path of the released checkpoint (``is_residual=True``).

What was removed relative to the reference, and why it is safe
----------------------------------------------------------------
The reference is derived from the Wan *video* VAE and carries three pieces of
vestigial video machinery:

1. **Feature caching (``feat_cache``/``feat_idx``).**  Used to stream video
   chunks through the causal 3-D convolutions.  For a single frame there is
   exactly one chunk, every cache slot is read as ``None`` exactly once, and
   the cache branches are provably no-ops (they only *store* state).  More
   importantly, the image-specialized ``QwenImage21CausalConv3d`` *raises*
   when handed a cache, so the reference itself can only ever process one
   chunk -- its multi-frame code path is dead code that would crash.
2. **Temporal resampling convolutions (``time_conv`` in ``Resample``).**
   These convolutions are only invoked from the cache branch for the second
   and later chunks; on the single (first) chunk they are skipped entirely.
   Their parameters do appear in the checkpoint, so
   :meth:`QwenImage21VAE.load_checkpoint` validates that exactly these
   parameters are the ones left unused (see
   ``Resample.unused_reference_params``).
3. **Tiled encode/decode, batch slicing, patchify/unpatchify.**  Not used by
   the released checkpoint's configuration (``patch_size=None``) and out of
   scope for this clean implementation.

Everything that influences the numbers for single-frame images is ported
verbatim: the RMS normalization (with its float32 upcast for half dtypes),
the padded 2-D convolutions over the folded frame axis, the average-pool
downsampling shortcut and duplicate-upsampling shortcut, nearest-exact
upsampling, and the single-head spatial attention in the mid block.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """RMS-style normalization over the channel dimension.

    Port of ``QwenImage21RMS_norm``.  Normalizes the input to unit L2 norm
    along the channel axis, then scales by ``sqrt(dim) * gamma`` (and an
    optional bias, unused by the released checkpoint).  For half-precision
    inputs the normalization runs in float32 and casts back, which the
    reference does to keep the small L2 norms numerically stable.

    Args:
        dim: Channel count being normalized.
        channel_first: Whether channels are dim 1 (True) or the last dim.
        images: Shape flavor of ``gamma``: ``(dim, 1, 1)`` for 4-D activations
            (used by the attention block) vs ``(dim, 1, 1, 1)`` for 5-D
            activations (used by residual blocks and output heads).  This
            matches the parameter shapes in the checkpoint.
        bias: Whether to learn an additive bias (default off, as released).
    """

    def __init__(self, dim: int, channel_first: bool = True, images: bool = True, bias: bool = False) -> None:
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)

        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        needs_fp32_normalize = x.dtype in (torch.float16, torch.bfloat16) or any(
            t in str(x.dtype) for t in ("float4_", "float8_")
        )
        normalized = F.normalize(
            x.float() if needs_fp32_normalize else x, dim=(1 if self.channel_first else -1)
        ).to(x.dtype)
        return normalized * self.scale * self.gamma + self.bias


class ImageCausalConv3d(nn.Conv2d):
    """The image specialization of Wan's causal 3-D convolution.

    Port of ``QwenImage21CausalConv3d``.  The input has a vestigial frame
    axis of size 1, ``(B, C_in, 1, H, W)``: the frame is folded away, the
    declared (symmetric) padding is applied manually, a standard 2-D
    convolution runs, and the frame axis is restored.  Extending
    ``nn.Conv2d`` (like the reference) keeps the checkpoint's parameter
    layout (``weight``: ``(C_out, C_in, kH, kW)``, plus ``bias``).

    Note:
        The reference accepts an optional ``cache_x`` argument that it
        unconditionally rejects with a ``ValueError`` -- the image
        specialization has no temporal context.  The argument (and the
        guaranteed failure) is dropped here; callers simply never pass a
        cache.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        # Re-interpret the declared 3-D-style padding on the 2-D plane.
        # F.pad order is (left, right, top, bottom); all call sites in this
        # model use symmetric padding, so the ordering is cosmetic.
        self._padding = (self.padding[1], self.padding[1], self.padding[0], self.padding[0])
        self.padding = (0, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 5 or x.shape[2] != 1:
            raise ValueError(
                f"ImageCausalConv3d expects (B, C, 1, H, W) with exactly one frame, "
                f"got shape {tuple(x.shape)}; the Qwen-Image-2.1 VAE is an image model"
            )
        x = x.squeeze(2)
        x = F.pad(x, list(self._padding))
        x = super().forward(x)
        return x.unsqueeze(2)


class AvgDown3D(nn.Module):
    """Average-pooling downsampling shortcut.

    Port of ``QwenImage21AvgDown3D`` (Wan heritage).  Groups
    ``in_channels * factor_t * factor_s * factor_s`` inputs into
    ``out_channels`` outputs by averaging ``group_size`` of them, after
    optionally padding the (single) frame axis and folding spatial 2x2
    neighbourhoods.  For the released checkpoint this block is used with
    ``factor_t in {1, 2}`` and ``factor_s in {1, 2}``; with ``factor_t=2``
    the single frame is zero-padded to two frames and averaged, which halves
    the signal -- a quirk of the reference that is preserved verbatim.
    """

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1) -> None:
        super().__init__()
        factor = factor_t * factor_s * factor_s
        if in_channels * factor % out_channels != 0:
            raise ValueError(
                f"`in_channels` ({in_channels}) times the downsampling factor ({factor}) must be divisible by "
                f"`out_channels` ({out_channels})."
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor
        self.group_size = in_channels * factor // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        pad = (0, 0, 0, 0, pad_t, 0)
        x = F.pad(x, pad)
        B, C, T, H, W = x.shape
        x = x.view(
            B, C, T // self.factor_t, self.factor_t, H // self.factor_s, self.factor_s, W // self.factor_s, self.factor_s
        )
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(B, C * self.factor, T // self.factor_t, H // self.factor_s, W // self.factor_s)
        x = x.view(B, self.out_channels, self.group_size, T // self.factor_t, H // self.factor_s, W // self.factor_s)
        x = x.mean(dim=2)
        return x


class DupUp3D(nn.Module):
    """Duplicate-upsampling shortcut (inverse of :class:`AvgDown3D`).

    Port of ``QwenImage21DupUp3D``.  Repeats each input channel
    ``out_channels * factor / in_channels`` times and folds the repeats into
    the temporal and spatial axes, scaling T by ``factor_t`` and H/W by
    ``factor_s``.  For single-frame decoding, blocks with ``factor_t=2``
    produce two frames of which the *first* is dropped (``first_chunk=True``
    in the reference decoder), restoring T=1; this must be preserved exactly
    or the shortcut adds a spurious frame.
    """

    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        if out_channels * self.factor % in_channels != 0:
            raise ValueError(
                f"`out_channels` ({out_channels}) times the upsampling factor "
                f"({self.factor}) must be divisible by `in_channels` ({in_channels})."
            )
        self.repeats = out_channels * self.factor // in_channels

    def forward(self, x: torch.Tensor, first_chunk: bool = False) -> torch.Tensor:
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.view(
            x.size(0),
            self.out_channels,
            self.factor_t,
            self.factor_s,
            self.factor_s,
            x.size(2),
            x.size(3),
            x.size(4),
        )
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(
            x.size(0),
            self.out_channels,
            x.size(2) * self.factor_t,
            x.size(4) * self.factor_s,
            x.size(6) * self.factor_s,
        )
        if first_chunk:
            # Drop the duplicated leading frame (T=1 -> 2 -> 1 for factor_t=2).
            x = x[:, :, self.factor_t - 1 :, :, :]
        return x


class Upsample(nn.Upsample):
    """``nn.Upsample`` that computes in float32 and casts back.

    Port of ``QwenImage21Upsample``: nearest-exact 2x upsampling with a
    float32 upcast to keep half-precision interpolation deterministic.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).type_as(x)


class Resample(nn.Module):
    """Spatial resampling between levels (2x up/down).

    Port of ``QwenImage21Resample`` restricted to what is reachable for
    single-frame inputs.  Modes ``"upsample2d"``/``"upsample3d"`` share the
    same module sequence (nearest-exact 2x upsample followed by a 3x3 conv);
    modes ``"downsample2d"``/``"downsample3d"`` share an asymmetric
    (right/bottom) zero pad followed by a stride-2 3x3 conv.  The only
    difference between the 2-D and 3-D mode names is a temporal convolution
    (``time_conv``) that the reference invokes *only* for the second and
    later video chunks; it never runs for single-frame images, so the 3-D
    mode names are accepted as aliases of the 2-D behaviour here.

    The parameters the reference *would* have created for those never-invoked
    temporal convolutions are recorded in ``unused_reference_params`` so that
    :meth:`QwenImage21VAE.load_checkpoint` can verify that the checkpoint's
    extra parameters are exactly the expected vestigial ones.
    """

    _UPSAMPLE_MODES = ("upsample2d", "upsample3d")
    _DOWNSAMPLE_MODES = ("downsample2d", "downsample3d")

    def __init__(self, dim: int, mode: str, upsample_out_dim: int | None = None) -> None:
        super().__init__()
        self.dim = dim
        self.mode = mode

        if upsample_out_dim is None:
            upsample_out_dim = dim // 2

        # Parameters (name -> shape) that the reference implementation would
        # have created for the never-invoked temporal convolutions.
        self.unused_reference_params: dict[str, tuple[int, ...]] = {}

        if mode in self._UPSAMPLE_MODES:
            self.resample = nn.Sequential(
                Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, upsample_out_dim, 3, padding=1),
            )
            if mode == "upsample3d":
                # Reference: self.time_conv = QwenImage21CausalConv3d(dim, dim * 2, (1, 1), padding=(0, 0))
                self.unused_reference_params["time_conv.weight"] = (dim * 2, dim, 1, 1)
                self.unused_reference_params["time_conv.bias"] = (dim * 2,)
        elif mode in self._DOWNSAMPLE_MODES:
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
            if mode == "downsample3d":
                # Reference: self.time_conv = QwenImage21CausalConv3d(dim, dim, (1, 1), stride=(1, 1), padding=(0, 0))
                self.unused_reference_params["time_conv.weight"] = (dim, dim, 1, 1)
                self.unused_reference_params["time_conv.bias"] = (dim,)
        elif mode == "none":
            self.resample = nn.Identity()
        else:
            raise ValueError(f"Unknown resample mode: {mode!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = x.size()
        # Fold the (single) frame axis into the batch for the 2-D ops.
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        x = self.resample(x)
        x = x.view(b, t, x.size(1), x.size(2), x.size(3)).permute(0, 2, 1, 3, 4)
        return x


class ResidualBlock(nn.Module):
    """Pre-activation residual block (RMSNorm -> SiLU -> conv, twice).

    Port of ``QwenImage21ResidualBlock``.  The shortcut is a 1x1 convolution
    when the channel count changes, otherwise identity.  The reference's
    feature-cache branches are removed (see module docstring).
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.nonlinearity = nn.SiLU()

        self.norm1 = RMSNorm(in_dim, images=False)
        self.conv1 = ImageCausalConv3d(in_dim, out_dim, 3, padding=1)
        self.norm2 = RMSNorm(out_dim, images=False)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = ImageCausalConv3d(out_dim, out_dim, 3, padding=1)
        self.conv_shortcut = ImageCausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_shortcut(x)
        x = self.norm1(x)
        x = self.nonlinearity(x)
        x = self.conv1(x)
        x = self.norm2(x)
        x = self.nonlinearity(x)
        x = self.dropout(x)
        x = self.conv2(x)
        return x + h


class AttentionBlock(nn.Module):
    """Single-head self-attention over spatial positions.

    Port of ``QwenImage21AttentionBlock``.  The (folded-frame) activation is
    RMS-normalized over channels, projected to QKV with 1x1 convolutions,
    attended with ``F.scaled_dot_product_attention`` across all spatial
    positions, projected back, and added residually.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        batch_size, channels, time, height, width = x.size()

        x = x.permute(0, 2, 1, 3, 4).reshape(batch_size * time, channels, height, width)
        x = self.norm(x)

        qkv = self.to_qkv(x)
        qkv = qkv.reshape(batch_size * time, 1, channels * 3, -1)
        qkv = qkv.permute(0, 1, 3, 2).contiguous()
        q, k, v = qkv.chunk(3, dim=-1)

        x = F.scaled_dot_product_attention(q, k, v)

        x = x.squeeze(1).permute(0, 2, 1).reshape(batch_size * time, channels, height, width)
        x = self.proj(x)

        x = x.view(batch_size, time, channels, height, width)
        x = x.permute(0, 2, 1, 3, 4)

        return x + identity


class MidBlock(nn.Module):
    """Middle block: resnet, then (attention, resnet) pairs.

    Port of ``QwenImage21MidBlock`` with the released checkpoint's
    ``num_layers=1`` default (one attention sandwiched by two resnets).
    """

    def __init__(self, dim: int, dropout: float = 0.0, num_layers: int = 1) -> None:
        super().__init__()
        self.dim = dim

        resnets = [ResidualBlock(dim, dim, dropout)]
        attentions = []
        for _ in range(num_layers):
            attentions.append(AttentionBlock(dim))
            resnets.append(ResidualBlock(dim, dim, dropout))
        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.resnets[0](x)
        for attn, resnet in zip(self.attentions, self.resnets[1:]):
            if attn is not None:
                x = attn(x)
            x = resnet(x)
        return x


class ResidualDownBlock(nn.Module):
    """Downsampling level of the residual encoder.

    Port of ``QwenImage21ResidualDownBlock``.  Main path: ``num_res_blocks``
    residual blocks followed by an optional 2x downsampler.  Shortcut path:
    :class:`AvgDown3D` average pooling of the block input.  The two paths are
    added, so gradient/checkpoint mismatches in either path show up as
    reconstruction error.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float,
        num_res_blocks: int,
        temperal_downsample: bool = False,
        down_flag: bool = False,
    ) -> None:
        super().__init__()

        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )

        resnets = []
        for _ in range(num_res_blocks):
            resnets.append(ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim
        self.resnets = nn.ModuleList(resnets)

        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            self.downsampler = Resample(out_dim, mode=mode)
        else:
            self.downsampler = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_copy = x.clone()
        for resnet in self.resnets:
            x = resnet(x)
        if self.downsampler is not None:
            x = self.downsampler(x)
        return x + self.avg_shortcut(x_copy)


class ResidualUpBlock(nn.Module):
    """Upsampling level of the residual decoder.

    Port of ``QwenImage21ResidualUpBlock``.  Main path: ``num_res_blocks + 1``
    residual blocks followed by an optional 2x upsampler.  Shortcut path:
    :class:`DupUp3D` duplication of the block input (with the first-chunk
    frame drop for temporal upsampling).  The two paths are added.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        dropout: float = 0.0,
        temperal_upsample: bool = False,
        up_flag: bool = False,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        if up_flag:
            self.avg_shortcut = DupUp3D(
                in_dim,
                out_dim,
                factor_t=2 if temperal_upsample else 1,
                factor_s=2,
            )
        else:
            self.avg_shortcut = None

        resnets = []
        current_dim = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(ResidualBlock(current_dim, out_dim, dropout))
            current_dim = out_dim
        self.resnets = nn.ModuleList(resnets)

        if up_flag:
            upsample_mode = "upsample3d" if temperal_upsample else "upsample2d"
            self.upsampler = Resample(out_dim, mode=upsample_mode, upsample_out_dim=out_dim)
        else:
            self.upsampler = None

    def forward(self, x: torch.Tensor, first_chunk: bool = True) -> torch.Tensor:
        x_copy = x.clone()

        for resnet in self.resnets:
            x = resnet(x)

        if self.upsampler is not None:
            x = self.upsampler(x)

        if self.avg_shortcut is not None:
            x = x + self.avg_shortcut(x_copy, first_chunk=first_chunk)

        return x
