"""Image and latent preprocessing for the Qwen-Image-2.1 VAE.

The Qwen-Image-2.1 pipeline (``diffusers.pipelines.qwenimage21``) feeds the
VAE as follows -- this module reproduces exactly those value conversions:

Encode path (image -> latent):
    1. The PIL image is converted to RGBA (the VAE has 4 input channels --
       RGB plus alpha) and resized so that dimensions are multiples of
       ``vae_scale_factor * 2`` upstream of the VAE.
    2. ``VaeImageProcessor.preprocess`` (with its default
       ``do_normalize=True``) maps the ``[0, 1]`` float tensor to ``[-1, 1]``
       via ``2 * x - 1``.
    3. A single-frame axis is appended: ``(B, 4, H, W) -> (B, 4, 1, H, W)``.
    4. ``vae.encode(...).latent_dist.mode()`` produces the raw latent; the
       pipeline then standardizes it for the transformer with
       ``(latent - latents_mean) / latents_std`` (see ``normalize_latents``).

Decode path (latent -> image):
    1. The pipeline un-standardizes transformer latents with
       ``latent * latents_std + latents_mean`` (see ``denormalize_latents``).
    2. ``vae.decode`` returns the image clamped to ``[-1, 1]`` with a
       vestigial single-frame axis.
    3. ``VaeImageProcessor.postprocess`` maps ``[-1, 1]`` back to ``[0, 1]``
       via ``(x * 0.5 + 0.5).clamp(0, 1)`` (see ``postprocess_image``).

This module's public functions implement steps 2/3 of the encode path
(:func:`preprocess_image`), step 3 of the decode path
(:func:`postprocess_image`), the latent standardization steps
(:func:`normalize_latents` / :func:`denormalize_latents`), and a convenience
for the RGBA requirement (:func:`rgb_to_rgba`).
"""

from __future__ import annotations

import warnings

import torch

# Tolerance for the advisory [0, 1] input-range check in `preprocess_image`.
# Resampling with e.g. Lanczos can ring slightly outside [0, 1]; anything
# within this tolerance is considered fine, while grossly out-of-range inputs
# (e.g. an image already normalized to [-1, 1]) produce a warning.
_RANGE_WARNING_TOL = 0.05


def _validate_floating(name: str, tensor: torch.Tensor) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_floating_point():
        raise TypeError(
            f"{name} must have a floating-point dtype (expected float32 in [0, 1]), "
            f"got {tensor.dtype}"
        )


def preprocess_image(
    image: torch.Tensor,
    *,
    in_channels: int = 4,
    spatial_compression_ratio: int = 16,
) -> torch.Tensor:
    """Validate a ``[0, 1]`` image and convert it to VAE input format.

    The input may be ``(C, H, W)``, ``(B, C, H, W)`` or ``(B, C, 1, H, W)``
    (the Qwen-Image-2.1 VAE is single-frame; a trailing frame axis of size 1
    is accepted for pipeline compatibility).  The output is always the 5-D
    model-input layout ``(B, C, 1, H, W)`` with values rescaled from ``[0, 1]``
    to ``[-1, 1]`` (``2 * x - 1``, matching ``VaeImageProcessor.normalize``).

    Args:
        image: Float tensor with values in ``[0, 1]``.  Float32 is the
            expected/preferred dtype; other float dtypes are passed through.
        in_channels: Expected channel count (4 = RGBA for this VAE).
        spatial_compression_ratio: The VAE's spatial compression factor
            (16 for Qwen-Image-2.1); ``H`` and ``W`` must be divisible by it.

    Returns:
        Tensor of shape ``(B, C, 1, H, W)`` with values in ``[-1, 1]``.

    Raises:
        TypeError: If ``image`` is not a floating-point tensor.
        ValueError: If the shape is not 3-D/4-D/5-D image-like, the channel
            count is wrong, the frame axis (if present) is not 1, or ``H``/``W``
            are not positive multiples of ``spatial_compression_ratio``.

    Warns:
        UserWarning: If values fall outside ``[0, 1]`` by more than a small
            tolerance (advisory only: the most common cause is passing an
            image already normalized to ``[-1, 1]``).
    """
    _validate_floating("image", image)

    if image.dim() == 3:
        x = image.unsqueeze(0)
        has_frame_axis = False
    elif image.dim() == 4:
        x = image
        has_frame_axis = False
    elif image.dim() == 5:
        if image.shape[2] != 1:
            raise ValueError(
                f"image must have a single frame (got {image.shape[2]}); the "
                "Qwen-Image-2.1 VAE is an image model and does not process video"
            )
        x = image
        has_frame_axis = True
    else:
        raise ValueError(
            f"image must have 3 (C,H,W), 4 (B,C,H,W) or 5 (B,C,1,H,W) dimensions, "
            f"got shape {tuple(image.shape)}"
        )

    # Channel/H/W live on different axes for 4-D (B,C,H,W) vs 5-D
    # (B,C,1,H,W) layouts; indexing them uniformly via shape[-3] would read
    # the *frame* axis as channels for 5-D inputs.
    if has_frame_axis:
        channels, height, width = x.shape[1], x.shape[3], x.shape[4]
    else:
        channels, height, width = x.shape[1], x.shape[2], x.shape[3]
    if channels != in_channels:
        raise ValueError(
            f"image must have {in_channels} channels (RGBA), got {channels}. "
            "Use rgb_to_rgba() to append an opaque alpha channel to an RGB image."
        )
    if height <= 0 or width <= 0:
        raise ValueError(f"image height and width must be positive, got H={height}, W={width}")
    if height % spatial_compression_ratio != 0 or width % spatial_compression_ratio != 0:
        raise ValueError(
            f"image height and width must be divisible by the VAE spatial compression "
            f"ratio {spatial_compression_ratio} (i.e. H, W must be multiples of "
            f"{spatial_compression_ratio}), got H={height}, W={width}"
        )

    if not has_frame_axis:
        x = x.unsqueeze(2)

    mins_maxes_ok = bool(
        (x >= -_RANGE_WARNING_TOL).all() and (x <= 1 + _RANGE_WARNING_TOL).all()
    )
    if not mins_maxes_ok:
        warnings.warn(
            "preprocess_image expects values in [0, 1] but the input falls outside "
            "that range (min={:.4f}, max={:.4f}). If the image is already normalized "
            "to [-1, 1], do NOT pass it through preprocess_image again.".format(
                float(x.min()), float(x.max())
            ),
            UserWarning,
            stacklevel=2,
        )

    # [0, 1] -> [-1, 1], exactly matching VaeImageProcessor.normalize.
    return 2.0 * x - 1.0


def postprocess_image(output: torch.Tensor) -> torch.Tensor:
    """Convert a decoded VAE output back to a ``[0, 1]`` image tensor.

    This mirrors ``VaeImageProcessor.postprocess`` for tensor outputs: values
    are mapped from ``[-1, 1]`` to ``[0, 1]`` via ``(x * 0.5 + 0.5)`` and
    clamped to ``[0, 1]``; the vestigial single-frame axis produced by
    ``QwenImage21VAE.decode`` is removed, so a 5-D ``(B, C, 1, H, W)``
    input yields a 4-D ``(B, C, H, W)`` output.

    Args:
        output: Tensor with shape ``(B, C, H, W)`` or ``(B, C, 1, H, W)`` and
            values in ``[-1, 1]`` (e.g. the return value of
            ``QwenImage21VAE.decode``).

    Returns:
        Tensor of shape ``(B, C, H, W)`` with values in ``[0, 1]``.

    Raises:
        TypeError: If ``output`` is not a floating-point tensor.
        ValueError: If the shape is not 4-D/5-D image-like or a 5-D input has
            more than one frame.
    """
    _validate_floating("output", output)
    if output.dim() == 5:
        if output.shape[2] != 1:
            raise ValueError(
                f"output must have a single frame (got {output.shape[2]}); the "
                "Qwen-Image-2.1 VAE is an image model and does not produce video"
            )
        output = output.squeeze(2)
    if output.dim() != 4:
        raise ValueError(
            f"output must have 4 (B,C,H,W) or 5 (B,C,1,H,W) dimensions, got shape "
            f"{tuple(output.shape)}"
        )
    return (output * 0.5 + 0.5).clamp(0, 1)


def _stats_like(latents: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Reshape per-channel statistics so they broadcast against ``latents``.

    Per-channel statistics are stored as flat vectors of length ``z_dim``.
    For a 5-D latent ``(B, z_dim, 1, h, w)`` they must be viewed as
    ``(1, z_dim, 1, 1, 1)`` and for a 4-D latent ``(B, z_dim, h, w)`` as
    ``(1, z_dim, 1, 1)``.  Viewing them the other way round would silently
    broadcast the channel statistics along the *batch* axis and corrupt
    results, hence this explicit, shape-aware reshape.
    """
    if latents.dim() == 5:
        shape = (1, -1, 1, 1, 1)
    elif latents.dim() == 4:
        shape = (1, -1, 1, 1)
    else:
        raise ValueError(
            f"latents must have 4 (B,z_dim,h,w) or 5 (B,z_dim,1,h,w) dimensions, "
            f"got shape {tuple(latents.shape)}"
        )
    stats = torch.as_tensor(values, dtype=latents.dtype, device=latents.device).view(shape)
    if stats.shape[1] != latents.shape[1]:
        raise ValueError(
            f"Statistics have {stats.shape[1]} channels but latents have {latents.shape[1]}"
        )
    return stats


def normalize_latents(
    latents: torch.Tensor, latents_mean, latents_std
) -> torch.Tensor:
    """Standardize raw VAE latents to the transformer's latent space.

    The Qwen-Image-2.1 pipeline applies exactly this transformation to
    ``vae.encode(image).mode()`` before feeding the diffusion transformer:
    ``latents = (latents - latents_mean) / latents_std`` with per-channel
    statistics from the VAE config.

    Args:
        latents: Raw VAE latents, ``(B, z_dim, h, w)`` or ``(B, z_dim, 1, h, w)``.
        latents_mean: Per-channel mean (sequence or tensor of length ``z_dim``).
        latents_std: Per-channel standard deviation (sequence or tensor of
            length ``z_dim``).

    Returns:
        Standardized latents with the input's shape and dtype.
    """
    _validate_floating("latents", latents)
    mean = _stats_like(latents, latents_mean)
    std = _stats_like(latents, latents_std)
    return (latents - mean) / std


def denormalize_latents(
    latents: torch.Tensor, latents_mean, latents_std
) -> torch.Tensor:
    """Un-standardize transformer latents back to raw VAE latents.

    Inverse of :func:`normalize_latents`; the Qwen-Image-2.1 pipeline applies
    exactly this transformation (``latents * latents_std + latents_mean``)
    before calling ``vae.decode``.

    Args:
        latents: Standardized latents, ``(B, z_dim, h, w)`` or
            ``(B, z_dim, 1, h, w)``.
        latents_mean: Per-channel mean (sequence or tensor of length ``z_dim``).
        latents_std: Per-channel standard deviation (sequence or tensor of
            length ``z_dim``).

    Returns:
        Raw VAE latents with the input's shape and dtype.
    """
    _validate_floating("latents", latents)
    mean = _stats_like(latents, latents_mean)
    std = _stats_like(latents, latents_std)
    return latents * std + mean


def rgb_to_rgba(image: torch.Tensor) -> torch.Tensor:
    """Append an opaque alpha channel to an RGB image tensor.

    The Qwen-Image-2.1 VAE consumes 4-channel RGBA images (the reference
    pipeline converts every input PIL image to RGBA).  Most synthetic or
    library-processed images are RGB, so this convenience prepends the VAE's
    expected channel layout by appending ``alpha = 1.0``.

    Args:
        image: Float tensor whose channel dimension (``-3``) is 3, with any
            batch/frame layout, e.g. ``(3, H, W)`` or ``(B, 3, H, W)``.

    Returns:
        Tensor with the same layout and a channel dimension of 4.

    Raises:
        TypeError: If ``image`` is not a floating-point tensor.
        ValueError: If the channel dimension is not 3.
    """
    _validate_floating("image", image)
    if image.dim() < 3 or image.shape[-3] != 3:
        raise ValueError(
            f"image must have 3 channels on dimension -3 (RGB), got shape "
            f"{tuple(image.shape)}"
        )
    alpha = torch.ones_like(image[..., :1, :, :])
    return torch.cat([image, alpha], dim=-3)
