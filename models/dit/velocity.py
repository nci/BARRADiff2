"""Image-space velocity model around the token-space DiT.

:class:`ImageVelocityModel` adapts :class:`dit.dit.DiT` to the
``rectified_flow`` velocity contract

    v = model(x_t, t, **context),  v.shape == x_t.shape,  t is [B]

so the DiT can be trained with ``FlowMatchingLoss`` and sampled with the
Euler/Heun solvers directly, without the caller ever touching tokens.

Mapping ([B, C, H, W] <-> tokens), mirroring the reference design where
a VAE + 2x2 patchify produces the DiT's input tokens:

* the image is cut into ``patch_size x patch_size`` patches; one token
  carries a patch with layout ``(channel, patch_row, patch_col)`` - the
  same per-token layout as the reference's patchify;
* token grid ids are ``(0, row, col, 0)``; conditioning tokens use the
  same positions but a distinct axis-3 id (``cond_axis_id``, default -1,
  the reference's convention for telling reference-stream tokens apart
  from target-stream tokens at the same position);
* per-sample timesteps: image tokens carry the sample's ``t``, conditioning
  tokens stay at ``t = 0`` (a clean condition is time-independent, as in
  the reference's sampler, which only ever fills the image timesteps);
* the DiT's per-token image velocities are unfolded back to [B, C, H, W].

``patch_size = 1`` makes a token a pixel; larger patches trade resolution
of the token grid for token width (and speed).
"""

from __future__ import annotations

from typing import Optional, Union

import torch
from torch import Tensor, nn

from .dit import DiT, DiTConfig
from .packing import grid_ids, pack

__all__ = ["ImageVelocityModel"]


class ImageVelocityModel(nn.Module):
    """[B, C, H, W] velocity model wrapping the token-space :class:`DiT`.

    Args:
        config: :class:`DiTConfig` in *image space* - ``image_channels``
            must match the leading-channel count of ``x_t`` and
            ``cond_channels`` that of ``image_cond``. The token-space DiT
            is built from it with token widths
            ``channels * patch_size**2`` (a token carries a whole patch).
        patch_size: pixels per token side (H and W must be divisible by
            it). Token width is ``image_channels * patch_size**2``.
        cond_axis_id: RoPE axis-3 id for conditioning tokens (0 would make
            cond ids identical to image ids).

    forward(x_t, t, image_cond=None) with

        x_t:       [B, image_channels, H, W] noised target,
        t:         scalar or [B] / [1] timesteps (broadcast over the batch),
        image_cond:[B, cond_channels, H, W] clean conditioning image, or
                   None for an unconditional model,

    returns the velocity [B, image_channels, H, W] (same dtype/device as
    ``x_t``; the module must be in that dtype too, like any nn.Module).
    """

    def __init__(self, config: DiTConfig, patch_size: int = 1, cond_axis_id: float = -1.0):
        super().__init__()
        if not isinstance(patch_size, int) or isinstance(patch_size, bool) or patch_size <= 0:
            raise ValueError(f"patch_size must be a positive integer, got {patch_size!r}.")
        self.config = config
        self.patch_size = patch_size
        self.cond_axis_id = float(cond_axis_id)
        # A token carries a whole (channel, patch_row, patch_col) patch, so
        # the token-space DiT sees channels * patch_size**2 per token.
        token_config = DiTConfig(
            image_channels=config.image_channels * patch_size * patch_size,
            cond_channels=config.cond_channels * patch_size * patch_size,
            hidden=config.hidden,
            heads=config.heads,
            depth=config.depth,
            depth_single=config.depth_single,
            mlp_ratio=config.mlp_ratio,
            axes_dim=config.axes_dim,
            theta=config.theta,
            time_embed_dim=config.time_embed_dim,
        )
        self.dit = DiT(token_config)

    # ------------------------------------------------------------------ #
    # [B, C, H, W] <-> tokens
    # ------------------------------------------------------------------ #

    @property
    def _token_width(self) -> int:
        return self.config.image_channels * self.patch_size * self.patch_size

    def _patchify(self, x: Tensor) -> Tensor:
        """[B, C, H, W] -> [B, h*w, C*p*p] tokens with per-token layout
        (channel, patch_row, patch_col) - the reference patchify layout."""
        b, c, height, width = x.shape
        p = self.patch_size
        h, w = height // p, width // p
        return x.reshape(b, c, h, p, w, p).permute(0, 2, 4, 1, 3, 5).reshape(b, h * w, c * p * p)

    def _unpatchify(self, tokens: Tensor, batch: int, channels: int, height: int, width: int) -> Tensor:
        """[B*h*w, C*p*p] velocities in packed order -> [B, C, H, W]."""
        p = self.patch_size
        h, w = height // p, width // p
        return tokens.reshape(batch, h, w, channels, p, p).permute(0, 3, 1, 4, 2, 5).reshape(batch, channels, height, width)

    # ------------------------------------------------------------------ #
    # validation
    # ------------------------------------------------------------------ #

    def _check_inputs(self, x_t: Tensor, t: Tensor, image_cond: Optional[Tensor]) -> tuple[Tensor, int]:
        """Loud validation of the velocity-contract seam.

        Defect risk mitigated: wrong channel counts, spatial sizes or
        batch sizes would otherwise fail deep inside packing/projections
        with opaque errors (or broadcast into a plausible-looking but
        wrong model call); integer inputs silently change path
        arithmetic, as in rectified_flow's own data checks.
        """
        if not torch.is_tensor(x_t):
            raise TypeError(f"x_t must be a torch.Tensor, got {type(x_t).__name__}.")
        if x_t.dtype not in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
            raise ValueError(
                f"x_t must be a floating point tensor, got dtype {x_t.dtype}."
            )
        if x_t.ndim != 4:
            raise ValueError(
                f"x_t must be [B, C, H, W], got shape {tuple(x_t.shape)}."
            )
        batch, channels, height, width = x_t.shape
        if channels != self.config.image_channels:
            raise ValueError(
                f"x_t has {channels} channels but the model was configured "
                f"for image_channels={self.config.image_channels}."
            )
        p = self.patch_size
        if height % p or width % p:
            raise ValueError(
                f"spatial size ({height}, {width}) must be divisible by "
                f"patch_size={p}."
            )
        if not torch.is_tensor(t):
            t = torch.as_tensor(t, device=x_t.device, dtype=x_t.dtype)
        if t.ndim > 1 or (t.ndim == 1 and t.shape[0] not in (batch, 1)):
            raise ValueError(
                f"t must be a scalar or 1-D with batch size {batch} (or 1), "
                f"got shape {tuple(t.shape)}."
            )
        if not t.is_floating_point():
            raise ValueError(f"t must be a floating point tensor, got dtype {t.dtype}.")
        if image_cond is not None:
            if not torch.is_tensor(image_cond):
                raise TypeError(
                    f"image_cond must be a torch.Tensor or None, got {type(image_cond).__name__}."
                )
            if image_cond.ndim != 4:
                raise ValueError(
                    f"image_cond must be [B, C, H, W], got shape {tuple(image_cond.shape)}."
                )
            if image_cond.shape[0] != batch:
                raise ValueError(
                    f"image_cond batch {image_cond.shape[0]} must match x_t batch {batch}."
                )
            if image_cond.shape[1] != self.config.cond_channels:
                raise ValueError(
                    f"image_cond has {image_cond.shape[1]} channels but the "
                    f"model was configured for cond_channels={self.config.cond_channels}."
                )
            if image_cond.shape[2:] != x_t.shape[2:]:
                raise ValueError(
                    f"image_cond spatial size {tuple(image_cond.shape[2:])} must "
                    f"match x_t spatial size {tuple(x_t.shape[2:])}."
                )
            if image_cond.dtype != x_t.dtype:
                raise ValueError(
                    f"image_cond dtype {image_cond.dtype} must match x_t dtype {x_t.dtype}."
                )
            if image_cond.device != x_t.device:
                raise ValueError(
                    f"image_cond device ({image_cond.device}) must match x_t device ({x_t.device})."
                )
        return t, batch

    # ------------------------------------------------------------------ #
    # packing
    # ------------------------------------------------------------------ #

    def _build_pack(self, x_t: Tensor, t: Tensor, image_cond: Optional[Tensor]) -> tuple:
        """Tokens, ids, per-sample timesteps -> the :class:`~dit.packing.Packed`
        batch handed to the DiT. Split out so tests can pin the token
        layout, the cond id tagging and the per-sample timestep fill."""
        batch, channels, height, width = x_t.shape
        p = self.patch_size
        tokens_per_sample = (height // p) * (width // p)

        image_tokens = self._patchify(x_t)
        ids = grid_ids(height // p, width // p, device=x_t.device)
        ids_cond = ids.clone()
        ids_cond[:, 3] = self.cond_axis_id
        cond_tokens = self._patchify(image_cond) if image_cond is not None else None

        samples = []
        for s in range(batch):
            cond = (cond_tokens[s], ids_cond) if cond_tokens is not None else None
            samples.append([cond, (image_tokens[s], ids)])
        packed = pack(samples)
        if t.ndim == 0:
            t = t.reshape(1).expand(batch)
        elif t.shape[0] == 1:
            t = t.expand(batch)
        # per-sample t on the image tokens; conditioning tokens stay at 0.
        packed.timesteps["image"] = (
            t.to(x_t.dtype).reshape(batch, 1).expand(batch, tokens_per_sample).reshape(-1)
        )
        return packed, tokens_per_sample

    # ------------------------------------------------------------------ #
    # forward
    # ------------------------------------------------------------------ #

    def forward(
        self,
        x_t: Tensor,
        t: Tensor,
        *,
        image_cond: Optional[Tensor] = None,
    ) -> Tensor:
        """Velocity prediction for the noised image, [B, C, H, W]."""
        t, batch = self._check_inputs(x_t, t, image_cond)
        packed, _ = self._build_pack(x_t, t, image_cond)
        v_tokens = self.dit(packed)  # (B * h * w, C * p * p), sample-major
        b, c, height, width = x_t.shape
        return self._unpatchify(v_tokens, b, c, height, width)
