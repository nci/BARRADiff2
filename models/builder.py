"""Factory + serialisation helpers for the velocity network.

The trainer stores the exact ``model_args`` dict next to every
checkpoint (inside ``training_states.pt``), and the inference script
rebuilds the network from it, so the architecture that produced a
checkpoint can always be reconstructed without guessing.  Both sides
must therefore go through ONE construction path - this module.

Defect risk mitigated: a checkpoint written by one architecture and
loaded into a differently-constructed network either crashes with an
opaque size-mismatch deep inside a projection or, when the shapes
happen to agree, silently evaluates the wrong function.  Routing every
construction through :func:`build_velocity_model` and validating the
RoPE geometry here keeps the ``model_args`` dict canonical.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping

from .dit import DiTConfig
from .dit.velocity import ImageVelocityModel

__all__ = ["default_axes_dim", "build_velocity_model", "model_args_from_config"]

#: Required keys of a ``model_args`` dict.  The two channel counts are
#: properties of the training set (target / conditioning latent
#: channels); everything else is architecture hyperparameter.
_REQUIRED_KEYS = ("image_channels", "cond_channels")


def default_axes_dim(hidden: int, heads: int) -> tuple[int, ...]:
    """RoPE axes for the (free, row, col, stream) id grid.

    The token ids carry four id columns (a free axis, the row, the
    column and a stream tag - see :func:`models.dit.grid_ids`), so the
    DiT needs four RoPE axes whose widths sum to the head width
    ``hidden // heads``.  Splitting the head width evenly across the
    four axes gives each axis width ``hidden // heads // 4``, which
    must be a positive EVEN integer (RoPE rotates position pairs), i.e.
    the head width must be divisible by 8.

    Raises:
        ValueError: if the head width is not divisible by 8 (no valid
            even 4-way split exists - a silently-truncated axis would
            misalign every rotation).
    """
    head_width = hidden // heads
    if hidden % heads != 0 or head_width % 8 != 0:
        raise ValueError(
            f"hidden ({hidden}) // heads ({heads}) = {head_width} is not "
            "divisible by 8: the four RoPE axes need an even, positive "
            "width each (hidden must be divisible by heads and the head "
            "width by 8)."
        )
    axis = head_width // 4
    return (axis, axis, axis, axis)


def _validate_model_args(model_args: Mapping[str, Any]) -> dict:
    args = dict(model_args)
    missing = [key for key in _REQUIRED_KEYS if key not in args]
    if missing:
        raise ValueError(
            f"model_args is missing the required key(s) {missing}; "
            "image_channels/cond_channels are dataset properties that "
            "must be recorded for a checkpoint to be rebuildable."
        )
    if "axes_dim" not in args:
        args["axes_dim"] = default_axes_dim(args["hidden"], args["heads"])
    return args


def build_velocity_model(model_args: Mapping[str, Any]) -> ImageVelocityModel:
    """Construct the velocity network from a ``model_args`` dict.

    The dict is a flat, fully serialisable mapping of the
    :class:`~models.dit.DiTConfig` fields plus ``patch_size`` (the
    latent-space patchify of :class:`~models.dit.ImageVelocityModel`).
    ``axes_dim`` may be omitted - it is then the canonical even 4-way
    head-width split of :func:`default_axes_dim`, which is what the
    trainer always records.

    Returns:
        A fresh :class:`~models.dit.ImageVelocityModel` in its
        initialisd, from-scratch state (the stability-critical zero-init
        of the modulation linears happens inside the DiT constructor).
    """
    args = _validate_model_args(model_args)
    patch_size = args.get("patch_size", 1)
    config = DiTConfig(
        image_channels=int(args["image_channels"]),
        cond_channels=int(args["cond_channels"]),
        hidden=int(args.get("hidden", 128)),
        heads=int(args.get("heads", 4)),
        depth=int(args.get("depth", 2)),
        depth_single=int(args.get("depth_single", 4)),
        mlp_ratio=float(args.get("mlp_ratio", 3.0)),
        axes_dim=tuple(int(a) for a in args["axes_dim"]),
        theta=float(args.get("theta", 10000.0)),
        time_embed_dim=int(args.get("time_embed_dim", 256)),
    )
    return ImageVelocityModel(config, patch_size=patch_size)


def model_args_from_config(
    image_channels: int,
    cond_channels: int,
    hidden: int,
    heads: int,
    depth: int,
    depth_single: int,
    mlp_ratio: float,
    patch_size: int,
    theta: float = 10000.0,
    time_embed_dim: int = 256,
) -> dict:
    """Assemble the canonical ``model_args`` dict from trainer settings.

    The trainer's flat hyperparameters (one CLI/config field each)
    become the checkpoint-serialisable dict of
    :func:`build_velocity_model`, with the RoPE axes derived once and
    recorded explicitly.
    """
    args = dict(
        image_channels=int(image_channels),
        cond_channels=int(cond_channels),
        hidden=int(hidden),
        heads=int(heads),
        depth=int(depth),
        depth_single=int(depth_single),
        mlp_ratio=float(mlp_ratio),
        patch_size=int(patch_size),
        theta=float(theta),
        time_embed_dim=int(time_embed_dim),
    )
    args["axes_dim"] = list(default_axes_dim(args["hidden"], args["heads"]))
    return args


def clone_model_args(model_args: Mapping[str, Any]) -> dict:
    """A deep, plain-python copy of a ``model_args`` dict."""
    return copy.deepcopy(dict(model_args))
