"""dit: a two-stream image Diffusion Transformer (DiT).

Architecture (faithful adaptation of the reference image DiT with the
text stream removed):

* two input modes, ``"image"`` (the noised target) and ``"image_cond"``
  (a clean conditioning image), each embedded into a shared hidden width;
* ``depth`` per-mode ("dual-stream") blocks process the two token streams
  separately, each modulated by its own adaLN vector;
* all tokens are then concatenated per sample into one single stream and
  run through ``depth_single`` shared blocks;
* per-sample attention over the packed tokens (samples never attend to
  each other), QK-RMSNorm, RoPE over the (axis0, row, col, stream) ids,
  parallel attention+MLP branches gated per block;
* a final adaLN layer predicts per-token velocities for the image mode
  only, in ``data["image"]`` order.

The library is model-agnostic about *content*: it never assumes how many
channels ``image``/``image_cond`` tokens carry (both are configuration),
and it depends on PyTorch only. :class:`dit.velocity.ImageVelocityModel`
adapts it to the ``rectified_flow`` velocity contract
``v = model(x_t, t, **context)``.
"""

from __future__ import annotations

from .packing import MODES, Packed, grid_ids, pack

__all__ = ["MODES", "Packed", "grid_ids", "pack", "DiTConfig", "DiT", "ImageVelocityModel"]
__version__ = "0.1.0"


def __getattr__(name: str):
    # Lazy re-exports keep `import dit` cheap and avoid import cycles at
    # package init; dit.py and velocity.py are importable directly.
    if name in ("DiTConfig", "DiT"):
        from . import dit as _dit

        return getattr(_dit, name)
    if name == "ImageVelocityModel":
        from . import velocity as _velocity

        return getattr(_velocity, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
