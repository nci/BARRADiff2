"""Two-stream image DiT: per-mode blocks, then shared single-stream blocks.

Faithful adaptation of the reference image-DiT architecture with the text
stream removed. Only the ``"image"`` (noised target) and ``"image_cond"``
(clean conditioning) token modes remain; every architectural component is
preserved:

* input projections per mode (channel counts are configuration, never
  assumed);
* a timestep MLP embedder per mode vector, per-mode adaLN modulation
  (``shift``, ``scale``, ``gate``) for the dual-stream *and* the shared
  single-stream blocks;
* ``depth`` per-mode blocks (the dual stream), then all tokens
  concatenated per sample and run through ``depth_single`` shared blocks
  (the single stream);
* parallel attention+MLP blocks: one adaLN-modulated layer norm feeds
  both branches, and a per-token ``gate`` scales their summed output into
  the residual stream;
* QK-RMSNorm followed by RoPE applied to (q, k);
* per-sample attention over the packed tokens (samples never attend to
  each other);
* a final adaLN layer predicting per-token velocities for the image mode
  only, in ``data["image"]`` order;
* an optional flow-map variant (``flow_map=True``) that adds a second
  timestep embedder for per-sample jump times (the reference's distilled
  sampler); a velocity model leaves it off.

Two deliberate deviations, both required for this library's use:

1. ``rmsnorm_rope`` disables autocast using ``x.device.type`` instead of
   the reference's hard-coded ``"cuda"`` (CPU runs must not construct a
   CUDA context).
2. :meth:`DiT.reset_parameters` exists: the reference ships pretrained
   weights, while this library must *train from scratch*, so the
   modulation-producing linears and the final projection are zero
   initialised (see its docstring for why that is the stability-critical
   choice).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint as _activation_checkpoint

from .packing import MODES, Packed

__all__ = ["DiTConfig", "DiT", "Block", "LastLayer", "ModeModulation", "MLPEmbedder",
           "QKNorm", "RMSNorm", "timestep_embedding", "rope", "rope_embed",
           "rmsnorm_rope", "layernorm_modulation", "packed_attention"]


@dataclass(frozen=True)
class DiTConfig:
    """Configuration of the DiT architecture.

    The reference model's constants become defaults-on-a-small-scale here;
    width and depth are fully configurable. ``image_channels`` and
    ``cond_channels`` are *required*: the model never assumes how many
    channels its inputs carry.

    Args:
        image_channels: channels per ``image`` token (the model output
            width).
        cond_channels: channels per ``image_cond`` token.
        hidden: transformer width (the residual stream).
        heads: attention heads; ``hidden // heads`` is the head width.
        depth: per-mode (dual-stream) blocks per mode.
        depth_single: shared single-stream blocks.
        mlp_ratio: MLP hidden width as a multiple of ``hidden``.
        axes_dim: RoPE width per id axis (one entry per id column). The
            entries must sum to the head width.
        theta: RoPE base frequency.
        time_embed_dim: width of the sine timestep embedding.
    """

    image_channels: int
    cond_channels: int
    hidden: int = 128
    heads: int = 4
    depth: int = 2
    depth_single: int = 4
    mlp_ratio: float = 3.0
    axes_dim: tuple[int, ...] = (8, 8, 8, 8)
    theta: float = 10000.0
    time_embed_dim: int = 256

    def __post_init__(self) -> None:
        for name, value in (("image_channels", self.image_channels),
                            ("cond_channels", self.cond_channels),
                            ("hidden", self.hidden),
                            ("heads", self.heads),
                            ("depth", self.depth),
                            ("depth_single", self.depth_single),
                            ("time_embed_dim", self.time_embed_dim)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if not isinstance(self.mlp_ratio, (int, float)) or isinstance(self.mlp_ratio, bool) \
                or self.mlp_ratio <= 0:
            raise ValueError(f"mlp_ratio must be a positive real, got {self.mlp_ratio!r}.")
        if not (isinstance(self.theta, (int, float)) and self.theta > 1):
            raise ValueError(f"theta must be a real > 1, got {self.theta!r}.")
        if not isinstance(self.axes_dim, tuple) or len(self.axes_dim) == 0:
            raise ValueError(f"axes_dim must be a non-empty tuple, got {self.axes_dim!r}.")
        if self.time_embed_dim % 2 != 0:
            raise ValueError(f"time_embed_dim must be even, got {self.time_embed_dim}.")
        for i, axis in enumerate(self.axes_dim):
            if not isinstance(axis, int) or axis <= 0 or axis % 2 != 0:
                raise ValueError(
                    f"axes_dim[{i}] must be a positive even integer, got {axis!r}."
                )
        if self.hidden % self.heads != 0:
            raise ValueError(
                f"hidden ({self.hidden}) must be divisible by heads ({self.heads})."
            )
        if sum(self.axes_dim) != self.hidden // self.heads:
            raise ValueError(
                f"axes_dim {self.axes_dim} must sum to the head width "
                f"hidden // heads = {self.hidden // self.heads}."
            )


def timestep_embedding(t: Tensor, dim: int = 256, max_period: int = 10000) -> Tensor:
    """Sine timestep embedding of ``t`` (in [0, 1]) into ``dim`` features.

    The timestep is scaled by 1000 (the diffusion-step convention of the
    reference design) and split into ``cos`` / ``sin`` halves.
    """
    t = 1000.0 * t
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(t)


def rope(pos: Tensor, dim: int, theta: float) -> Tensor:
    """RoPE rotation matrices for positions ``pos`` along one axis.

    ``pos (..., N)`` -> ``(..., N, dim // 2, 2, 2)``: per position-pair a
    2x2 rotation by ``pos / theta ** (2i / dim)``. Computed in float64 and
    cast back so long sequences keep exact rotations.
    """
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    out = torch.einsum("...n,d->...nd", pos, 1.0 / (theta**scale))
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    return out.reshape(*out.shape[:-1], 2, 2).float()


def rope_embed(ids: Tensor, axes_dim: tuple[int, ...], theta: float) -> Tensor:
    """ids (B, L, A) -> rotation matrices (B, 1, L, head_dim // 2, 2, 2).

    One rope block per id axis, concatenated along the pair axis; the
    head axis is left for broadcasting against the attention heads.
    """
    with torch.autocast(device_type=ids.device.type, enabled=False):
        emb = torch.cat([rope(ids[..., i], axes_dim[i], theta) for i in range(len(axes_dim))], dim=-3)
    return emb.unsqueeze(1)


def rmsnorm_rope(x: Tensor, scale: Tensor, freqs: Tensor, eps: float = 1e-6) -> Tensor:
    """Fused QK-RMSNorm + RoPE: normalise q/k to unit RMS, then rotate.

    Runs in float32 regardless of autocast (the reference computes its
    normalisation in full precision; a bf16 mean-of-squares loses the
    small normalising variance).
    """
    with torch.autocast(device_type=x.device.type, enabled=False):
        b, h, l, d = x.shape
        x_f = x.float()
        x_norm = x_f * x_f.pow(2).mean(-1, keepdim=True).add(eps).rsqrt() * scale.float()
        x_r, freqs = x_norm.reshape(b, h, l, d // 2, 1, 2), freqs.float()
        rotated = freqs[..., 0] * x_r[..., 0] + freqs[..., 1] * x_r[..., 1]
        return rotated.reshape(b, h, l, d).to(x.dtype)


def layernorm_modulation(x: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
    """adaLN: layer-norm then per-token affine ``(1 + scale) * ln + shift``."""
    return (1.0 + scale) * F.layer_norm(x, (x.shape[-1],), eps=1e-6) + shift


#: SDPA backends tried in priority order on CUDA.  cuDNN/flash fused
#: attention need sm80+; on older GPUs (e.g. V100/sm70) the mem-efficient
#: kernel is the fastest usable one, and MATH is the always-available
#: fallback.  Requesting CUDNN_ATTENTION alone aborts with
#: "No available kernel" on such GPUs.
_CUDA_SDP_PRIORITY = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION,
                      SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


def _sdp_context(q: Tensor):
    """A FRESH sdpa_kernel context manager for ``q``'s device.

    ``sdpa_kernel`` is a generator-based context manager - one instance
    cannot be entered twice, so each ``with`` needs its own.
    """
    if q.is_cuda:
        return sdpa_kernel(_CUDA_SDP_PRIORITY, set_priority=True)
    return sdpa_kernel(SDPBackend.MATH)


def packed_attention(q: Tensor, k: Tensor, v: Tensor, bounds: list[tuple[int, int]]) -> Tensor:
    """Per-sample attention over (1, H, L, D); samples never attend to each other.

    ``bounds[s] = (start, end)`` slices sample ``s``'s tokens out of the
    packed length; each slice attends only to itself. Output is
    ``(L, H*D)`` in packed order.

    Uniform packs (every sample contributing the same, nonzero token
    count) take an equivalent batched evaluation: per-sample attention
    with equal slice lengths is exactly batched attention over a
    ``(samples, heads, slice, dim)`` reshape of the same memory, so the
    fast path is a pure execution optimisation for training batches (one
    SDPA dispatch instead of one per sample). Ragged or empty-slice packs
    keep the reference's per-sample loop.
    """
    _, heads, length, dim = q.shape
    sizes = [end - start for start, end in bounds]
    if sizes and len(set(sizes)) == 1 and sizes[0] > 0 and sizes[0] * len(sizes) == length:
        batch, slice_len = len(sizes), sizes[0]
        reshape = lambda t: t.reshape(heads, batch, slice_len, dim).permute(1, 0, 2, 3)
        with _sdp_context(q):
            chunk = F.scaled_dot_product_attention(reshape(q), reshape(k), reshape(v))
        return chunk.permute(0, 2, 1, 3).reshape(length, heads * dim)
    out = torch.zeros(length, heads * dim, device=q.device, dtype=q.dtype)
    for start, end in bounds:
        if start == end:
            continue
        with _sdp_context(q):
            chunk = F.scaled_dot_product_attention(q[:, :, start:end], k[:, :, start:end], v[:, :, start:end])
        out[start:end] = chunk[0].transpose(0, 1).reshape(end - start, heads * dim)
    return out


class RMSNorm(nn.Module):
    """Scale-only RMS norm parameter container.

    Deliberately has no ``forward``: the scale is consumed by
    :func:`rmsnorm_rope`, which fuses the normalisation with the RoPE
    rotation (splitting them would materialise an extra q/k tensor per
    block).
    """

    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))


class QKNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.query_norm = RMSNorm(dim)
        self.key_norm = RMSNorm(dim)

    def forward(self, q: Tensor, k: Tensor, freqs: Tensor) -> tuple[Tensor, Tensor]:
        return rmsnorm_rope(q, self.query_norm.scale, freqs), rmsnorm_rope(k, self.key_norm.scale, freqs)


class MLPEmbedder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.in_layer = nn.Linear(in_dim, hidden_dim, bias=False)
        self.out_layer = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.out_layer(F.silu(self.in_layer(x)))


class ModeModulation(nn.Module):
    """Time vector -> per-token adaLN ``(shift, scale, gate)``."""

    def __init__(self, dim: int):
        super().__init__()
        self.lin = nn.Linear(dim, 3 * dim, bias=False)

    def forward(self, vec: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return tuple(self.lin(F.silu(vec)).chunk(3, dim=-1))  # shift, scale, gate


class LastLayer(nn.Module):
    def __init__(self, hidden: int, out_channels: int):
        super().__init__()
        self.linear = nn.Linear(hidden, out_channels, bias=False)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2 * hidden, bias=False))

    def forward(self, x: Tensor, vec: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(vec).chunk(2, dim=-1)
        return self.linear(layernorm_modulation(x, scale, shift))


class Block(nn.Module):
    """Parallel DiT block: one adaLN-modulated norm feeds an attention and
    an MLP branch whose outputs are summed and gated into the residual."""

    def __init__(self, hidden: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.heads = heads
        mlp_hidden = int(hidden * mlp_ratio)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp_in = nn.Linear(hidden, mlp_hidden * 2, bias=False)
        self.attn_out = nn.Linear(hidden, hidden, bias=False)
        self.mlp_out = nn.Linear(mlp_hidden, hidden, bias=False)
        self.norm = QKNorm(hidden // heads)

    def forward(self, x: Tensor, freqs: Tensor, bounds: list[tuple[int, int]], mod: tuple[Tensor, Tensor, Tensor]) -> Tensor:
        shift, scale, gate = mod
        x_mod = layernorm_modulation(x, scale, shift)
        split = lambda t: t.reshape(1, t.shape[0], self.heads, -1).transpose(1, 2)  # L (H D) -> 1 H L D
        q, k = self.norm(split(self.q_proj(x_mod)), split(self.k_proj(x_mod)), freqs)
        v = split(self.v_proj(x_mod))
        attn = packed_attention(q, k, v.to(q.dtype), bounds)
        gate_in, up = self.mlp_in(x_mod).chunk(2, dim=-1)
        return x + gate * (self.attn_out(attn) + self.mlp_out(F.silu(gate_in) * up))


class DiT(nn.Module):
    """Token-space DiT over packed image / image_cond batches.

    Args:
        config: :class:`DiTConfig`.
        flow_map: build the flow-map variant, whose forward additionally
            requires per-sample ``timesteps_ref`` (the time each sample
            jumps to in the reference's distilled sampler). Velocity
            models leave this off.

    forward(packed, timesteps_ref=None) returns the per-token velocity
    prediction for the image tokens, in ``packed.data["image"]`` order.
    """

    def __init__(self, config: DiTConfig, flow_map: bool = False) -> None:
        super().__init__()
        self.config = config
        self.flow_map = flow_map
        self.in_channels = {"image": config.image_channels, "image_cond": config.cond_channels}
        self.emb_in = nn.ModuleDict({m: nn.Linear(self.in_channels[m], config.hidden, bias=False) for m in MODES})
        self.time_in = MLPEmbedder(config.time_embed_dim, config.hidden)
        if flow_map:
            self.ref_time_in = MLPEmbedder(config.time_embed_dim, config.hidden)
        self.early_stream_modulations = nn.ModuleDict({k: ModeModulation(config.hidden) for k in MODES})
        self.single_stream_modulations = nn.ModuleDict({k: ModeModulation(config.hidden) for k in MODES})
        self.content_mode_blocks = nn.ModuleDict({
            m: nn.ModuleList([Block(config.hidden, config.heads, config.mlp_ratio) for _ in range(config.depth)])
            for m in MODES
        })
        self.single_blocks = nn.ModuleList([Block(config.hidden, config.heads, config.mlp_ratio) for _ in range(config.depth_single)])
        self.final_layer = nn.ModuleDict({"image": LastLayer(config.hidden, config.image_channels)})
        # Activation (gradient) checkpointing, off by default; a plain
        # attribute (not a buffer) so checkpoints/state dicts stay
        # byte-identical whether or not it was enabled during training.
        self.grad_checkpointing = False
        self.reset_parameters()

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Toggle per-block activation (gradient) checkpointing.

        When enabled AND gradients are being recorded, every transformer
        block's forward runs under ``torch.utils.checkpoint`` with
        ``use_reentrant=False``: the block's saved intermediates are
        discarded after forward and recomputed during backward, trading
        roughly one extra block forward for an O(depth)-fold reduction
        of activation memory.  Eval / no-grad forwards (inference, the
        EMA copy) and the from-scratch default are unaffected.
        """
        self.grad_checkpointing = bool(enabled)

    def _run_block(self, block: "Block", x: Tensor, freqs: Tensor,
                   bounds: list[tuple[int, int]], mod: tuple[Tensor, Tensor, Tensor]) -> Tensor:
        """Run one block, under activation checkpointing when enabled.

        The wrap decision lives HERE (the caller of the block), not
        inside :meth:`Block.forward`, so a recomputed forward calls the
        block directly and can never nest a second checkpoint region.
        """
        if self.grad_checkpointing and torch.is_grad_enabled():
            return _activation_checkpoint(block, x, freqs, bounds, mod,
                                          use_reentrant=False)
        return block(x, freqs, bounds, mod)

    def reset_parameters(self) -> None:
        """From-scratch initialisation; the stability-critical choice.

        The reference implementation is loaded from pretrained weights and
        never initialises itself. Training from scratch with PyTorch's
        default Linear init makes every block start with random-magnitude
        residuals: the modulation linears emit O(0.1-1) shift/scale/gate
        from step 0, so the residual stream drifts block by block and the
        final layer emits a random velocity of comparable magnitude to the
        target - the classic slow-start/unstable-start failure of DiTs.

        The fix (standard for adaLN DiTs, and the root-cause fix validated
        by the training tests) is to start every block as an exact
        identity and the whole network as the optimal constant predictor:

        * all ``ModeModulation.lin`` weights -> 0, so shift = scale = 0
          (the pre-branch norm is a plain LayerNorm) and gate = 0 (the
          residual branch contributes nothing): each block is exactly
          ``x -> x`` at step 0, giving undegraded gradient paths to every
          depth;
        * ``LastLayer``'s adaLN linear and output linear -> 0, so the
          network predicts ``v = 0`` at step 0 - the minimum-MSE constant
          velocity under ``L = ||v - (eps - x0)||^2`` - while gradients
          still reach every weight (through the gate and final-norm
          paths, which are linear in their inputs).

        Everything else keeps PyTorch's default init: with gates starting
        at zero, branch magnitudes are irrelevant at step 0, and the
        QK-RMSNorm bounds attention logits by construction.
        """
        for module in self.modules():
            if isinstance(module, ModeModulation):
                nn.init.zeros_(module.lin.weight)
            elif isinstance(module, LastLayer):
                nn.init.zeros_(module.adaLN_modulation[-1].weight)
                nn.init.zeros_(module.linear.weight)

    # ------------------------------------------------------------------ #
    # input validation
    # ------------------------------------------------------------------ #

    def _check_packed(self, packed: Packed) -> None:
        """Loud validation at the model seam.

        Defect risk mitigated: a wrong token width or id width would fail
        deep inside a projection with an opaque matmul error (or worse,
        silently broadcast for the 1-token phantom path); inconsistent
        sample counts would scramble the scatter-back of image outputs.
        """
        for m in MODES:
            for store, name in ((packed.data, "data"), (packed.ids, "ids"),
                                (packed.timesteps, "timesteps"), (packed.mode_indices, "mode_indices")):
                if m not in store:
                    raise KeyError(f"packed.{name} is missing mode {m!r}.")
        num_samples = packed.num_samples
        for m in MODES:
            if len(packed.mode_indices[m]) != num_samples:
                raise ValueError(
                    f"mode_indices[{m!r}] has {len(packed.mode_indices[m])} samples "
                    f"but mode 'image' defines {num_samples}; every mode must "
                    "record a range for every sample."
                )
            n_tokens = packed.data[m].shape[0]
            if packed.ids[m].shape[0] != n_tokens or packed.timesteps[m].shape[0] != n_tokens:
                raise ValueError(
                    f"mode {m!r}: data has {n_tokens} tokens but "
                    f"ids {packed.ids[m].shape[0]} / timesteps {packed.timesteps[m].shape[0]}; "
                    "all three must be aligned per token."
                )
            if n_tokens > 0 and packed.data[m].shape[1] != self.in_channels[m]:
                raise ValueError(
                    f"mode {m!r} tokens have {packed.data[m].shape[1]} channels but "
                    f"the model was configured for {self.in_channels[m]}."
                )
            if n_tokens > 0 and packed.ids[m].shape[1] != len(self.config.axes_dim):
                raise ValueError(
                    f"mode {m!r} ids have width {packed.ids[m].shape[1]} but the "
                    f"model has {len(self.config.axes_dim)} RoPE axes."
                )
            if n_tokens > 0 and not packed.data[m].is_floating_point():
                raise ValueError(f"mode {m!r} tokens must be floating point.")
        if not any(end > start for start, end in packed.mode_indices["image"]):
            raise ValueError(
                "the image mode is the output mode: at least one sample must "
                "carry image tokens."
            )

    # ------------------------------------------------------------------ #
    # forward
    # ------------------------------------------------------------------ #

    def forward(self, packed: Packed, timesteps_ref: Tensor | None = None) -> Tensor:
        """Velocity prediction for the image tokens, in packed.data['image'] order.

        timesteps_ref: flow-map models only - one jump time per sample.
        """
        if (timesteps_ref is not None) != self.flow_map:
            raise ValueError("timesteps_ref is required by, and only by, a flow-map DiT")
        self._check_packed(packed)
        if timesteps_ref is not None:
            if (not torch.is_tensor(timesteps_ref) or timesteps_ref.ndim != 1
                    or timesteps_ref.shape[0] != packed.num_samples):
                shape = tuple(timesteps_ref.shape) if torch.is_tensor(timesteps_ref) else type(timesteps_ref).__name__
                raise ValueError(
                    f"timesteps_ref must be 1-D with one entry per sample "
                    f"({packed.num_samples}), got {shape}."
                )
        data, ids, timesteps = dict(packed.data), dict(packed.ids), dict(packed.timesteps)
        for m in MODES:  # an empty mode gets one phantom token so the projections run; it is never attended
            if data[m].shape[0] == 0:
                data[m], ids[m], timesteps[m] = (
                    data[m].new_zeros(1, self.in_channels[m]),
                    ids[m].new_zeros(1, len(self.config.axes_dim)),
                    timesteps[m].new_zeros(1),
                )
        vec = {m: self.time_in(timestep_embedding(timesteps[m], self.config.time_embed_dim)) for m in MODES}
        if timesteps_ref is not None:
            ref = self.ref_time_in(timestep_embedding(timesteps_ref.to(timesteps["image"].dtype), self.config.time_embed_dim))
            for m in MODES:
                parts = [ref[s].expand(b - a, -1) for s, (a, b) in enumerate(packed.mode_indices[m]) if b > a]
                if parts:
                    vec[m] = vec[m] + torch.cat(parts)
        early = {m: self.early_stream_modulations[m](vec[m]) for m in MODES}
        single = {m: self.single_stream_modulations[m](vec[m]) for m in MODES}
        x = {m: self.emb_in[m](data[m]) for m in MODES}
        freqs = {m: rope_embed(ids[m][None], self.config.axes_dim, self.config.theta) for m in MODES}
        for d in range(self.config.depth):
            for m in MODES:
                x[m] = self._run_block(self.content_mode_blocks[m][d], x[m],
                                       freqs[m], packed.mode_indices[m], early[m])

        chunks, id_chunks, mods, bounds, placement, offset = [], [], ([], [], []), [], [], 0
        for s in range(packed.num_samples):
            start = offset
            for m in MODES:
                a, b = packed.mode_indices[m][s]
                if b > a:
                    chunks.append(x[m][a:b])
                    id_chunks.append(ids[m][a:b])
                    for i in range(3):
                        mods[i].append(single[m][i][a:b])
                    placement.append((m, a, b, offset))
                    offset += b - a
            bounds.append((start, offset))
        h = torch.cat(chunks)
        freqs_sm = rope_embed(torch.cat(id_chunks)[None], self.config.axes_dim, self.config.theta)
        mods = tuple(torch.cat(c) for c in mods)
        for block in self.single_blocks:
            h = self._run_block(block, h, freqs_sm, bounds, mods)

        image = torch.zeros_like(x["image"])
        for m, a, b, start in placement:
            if m == "image":
                image[a:b] = h[start : start + b - a]
        return self.final_layer["image"](image, vec["image"])
