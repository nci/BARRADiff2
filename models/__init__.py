"""Neural network models of the downscaling pipeline.

The package vendors the two-stream image Diffusion Transformer (DiT) and
the image-space velocity model that adapts it to the rectified-flow
velocity contract ``v = model(x_t, t, image_cond=...)``:

* :mod:`models.dit` - the token-space transformer (packing, blocks,
  RoPE, adaLN modulation) and :class:`~models.dit.ImageVelocityModel`,
  the [B, C, H, W] wrapper that patchifies latents into tokens and
  unfolds the per-token velocities back to image space.
* :mod:`models.builder` - the single factory both the trainer and the
  inference script use to construct the network from a serialisable
  ``model_args`` dict (so a checkpoint can always be rebuilt into the
  exact architecture that produced it).
"""

from .builder import build_velocity_model, model_args_from_config, default_axes_dim

__all__ = ["build_velocity_model", "model_args_from_config", "default_axes_dim"]
