"""The end-to-end pipeline: physical field → codec → VAE → codec → field.

This module composes the two halves of the library into the canonical
serving flow::

    physical field (float32, NaN = missing)
        │  codec.encode                     ── codec encoder
        ▼
    grey intensity image (float32, [0, 255], NaN where source NaN)
        │  NaN fill → runner.reconstruct    ── VAE encoder + VAE decoder
        ▼
    reconstructed grey image (float32, [0, 255])
        │  codec.decode                     ── codec decoder
        ▼
    reconstructed physical field (float32)

Scoring follows the source-fixed-mask convention: the valid set is fixed as
"positions where the *source* field and its encoding are finite", so a
transform that propagates NaNs differently can never change which pixels are
scored.  The decoded field is compared against the source field with the
masked MAE (:func:`optimal_codec_qwen_vae.metrics.masked_mae`); the
reconstructed image is additionally compared against the source image in
intensity units (tokenizer-only error, useful for debugging where in the
chain an error originates).

Typical use::

    from optimal_codec_qwen_vae import CompanderCodec, QwenVAERunner, roundtrip_field

    codec = CompanderCodec(64, alpha=0.5, adapt=True, adapt_lambda=1.0)
    for f in climatology_fields:          # e.g. six full-domain hours
        codec.train_bin_edges(f)
    runner = QwenVAERunner()              # loads the checkpoint once

    result = roundtrip_field(codec, runner, eval_crop)
    print(result.mae_physical, result.mae_intensity)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import masked_mae, valid_mask

__all__ = ["RoundtripResult", "roundtrip_field"]


@dataclass(frozen=True)
class RoundtripResult:
    """One field → field round trip through codec + VAE + codec.

    Attributes
    ----------
    source_image:
        The codec-encoded grey image, float32 ``[0, 255]``, NaN where the
        source field is NaN.
    reconstructed_image:
        The VAE's reconstruction of the NaN-filled source image, float32
        ``[0, 255]`` (the codec-decoder's input).
    decoded_field:
        The codec-decoded physical reconstruction, float32, NaN where the
        source image was NaN.
    mask:
        The source-fixed valid mask (finite in source field and source
        image) — the pixel set every metric is computed on.
    mae_physical:
        Masked MAE between source and decoded field, in the field's physical
        units.
    mae_intensity:
        Masked MAE between source and reconstructed *image*, in intensity
        units — the tokenizer-only error before codec decoding.
    """

    source_image: np.ndarray
    reconstructed_image: np.ndarray
    decoded_field: np.ndarray
    mask: np.ndarray
    mae_physical: float
    mae_intensity: float


def roundtrip_field(codec, runner, field: np.ndarray, *,
                    nan_fill_value: float = 0.0) -> RoundtripResult:
    """Run one field through codec-encode → VAE → codec-decode and score it.

    Parameters
    ----------
    codec:
        A trained :class:`~optimal_codec_qwen_vae.codec.CompanderCodec`
        (call :meth:`train_bin_edges` first; in adapt mode the encode call
        probes the crop and rebuilds the serving map — that is by design).
    runner:
        A :class:`~optimal_codec_qwen_vae.QwenVAERunner` (loads the VAE
        once; reuse it across calls).
    field:
        The evaluation field/crop, float32 (the codec's strict dtype
        contract); 2-D ``(H, W)`` or 3-D ``(B, H, W)`` with square ``%16``
        sides (256×256 for the canonical crop size).  NaN = missing data.
    nan_fill_value:
        Intensity substituted for NaN pixels before the VAE (0 = black, the
        missing-data convention).

    Returns
    -------
    RoundtripResult
        Images, decoded field, the source-fixed mask and the two masked
        MAEs.

    Raises
    ------
    TypeError
        If the field is not a float32 ndarray (the codec contract).
    ValueError
        If the crop has no valid (finite) pixels — scoring would be
        meaningless.
    """
    field = np.asarray(field)
    if field.ndim == 2:
        batch = field[None, ...]
    elif field.ndim == 3:
        batch = field
    else:
        raise ValueError(
            f"field must be (H, W) or (B, H, W), got shape {field.shape}")

    source_images = codec.encode(batch)                  # codec encoder
    masks = valid_mask(batch, source_images)             # source-fixed mask
    n_valid = int(np.count_nonzero(masks))
    if n_valid == 0:
        raise ValueError("roundtrip_field: no valid (finite) pixels in the "
                         "evaluation crop")

    # NaN cannot reach the VAE: fill before the tokenizer (identical
    # positions are excluded from scoring by the source-fixed mask).
    filled = np.nan_to_num(source_images, nan=nan_fill_value,
                           posinf=255.0, neginf=0.0)
    rec_images = np.asarray(runner.reconstruct(filled))  # VAE enc + dec
    if rec_images.shape != source_images.shape:
        # The runner returns (B, H, W); tolerate a batch-of-one squeeze.
        if rec_images.ndim == 3 and rec_images.shape[0] == 1 \
                and source_images.ndim == 2:
            rec_images = rec_images[0]
        if rec_images.shape != source_images.shape:
            raise ValueError(
                f"runner.reconstruct returned shape {rec_images.shape}, "
                f"expected {source_images.shape}")

    # codec decoder — the codec's decode contract is a single (H, W)
    # image, so a batch is decoded item by item.
    decoded = np.stack([
        codec.decode(np.ascontiguousarray(rec_images[i], dtype=np.float32))
        for i in range(rec_images.shape[0])], axis=0)

    mae_phys = masked_mae(batch, decoded, masks)
    mae_int = masked_mae(source_images, rec_images, masks)

    if field.ndim == 2:
        return RoundtripResult(
            source_image=source_images[0], reconstructed_image=rec_images[0],
            decoded_field=decoded[0], mask=masks[0],
            mae_physical=mae_phys, mae_intensity=mae_int)
    return RoundtripResult(
        source_image=source_images, reconstructed_image=rec_images,
        decoded_field=decoded, mask=masks,
        mae_physical=mae_phys, mae_intensity=mae_int)
