"""Causal latent encoding: optimal codec -> Qwen-Image-2.1 VAE.

A training sample's four physical crops

    input        the ERA5 variable crop (resampled to the target grid)
    input_orog   the BARRA-C2 orography crop (time-invariant)
    input_sftlf  the BARRA-C2 land-sea-fraction crop (time-invariant)
    target       the BARRA-C2 variable crop

are each mapped to a grey intensity image by a *fresh* per-field
KKT-optimal compander codec (one codec per variable: the map is a value
transform in that variable's physical units), and the grey images are
encoded to VAE latents with the ``rgb_opaque`` grey->RGBA adaptation:

    data['input']  = concat(latent_input, latent_input_orog,
                            latent_input_sftlf)   # along the channel axis
    data['target'] = latent_target

Causality contract (critical)
-----------------------------
The codec's bin edges are trained with
``codec.train_bin_edges(train_sample_crop)`` where the time step of
``train_sample_crop`` must be *less than or equal to* the time step of
the crop being encoded - a sample may never be encoded with a map that
has seen the future.  :func:`encode_training_sample` enforces this:
``train_time > sample_time`` raises :class:`ValueError`.  The default
(``train_crops=None, train_time=None``) trains each codec on the very
crop it is about to encode (time step equal to the sample - allowed);
the production worker passes the full-domain fields of the *same* query
time as ``train_crops`` (a richer climatology estimate, still causal).

Float32 and finiteness are enforced on every crop: the codec's contract
is strict float32, NaN would spread through the VAE's convolutions and
poison the whole latent (one NaN pixel contaminates far beyond its own
position), and a silently-cast dtype masks unit/scale bugs that surface
only as wrong magnitudes far downstream.

The bin edges are deliberately NOT serialised anywhere: the training set
stores latents only (the training task is latent -> latent; decoding
back to physical space is out of scope).  Never call
``codec.save_bin_edges`` in this pipeline.
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict, Optional

import numpy as np

from optimal_codec_qwen_vae import CompanderCodec, QwenVAERunner

__all__ = [
    "DEFAULT_CHANNEL_MODE",
    "DEFAULT_PATCH_SIZE",
    "SPATIAL_COMPRESSION",
    "FIELD_ORDER",
    "INPUT_LATENT_FIELDS",
    "DEFAULT_CODEC_CONFIG",
    "make_serving_codec",
    "assert_train_time_causal",
    "encode_fields_to_latents",
    "encode_training_sample",
    "validate_patch_size",
]

#: The grey -> RGBA adaptation of the runner: grey into RGB with a fully
#: opaque alpha plane (``g, g, g, 1``), averaging only the reconstructed
#: RGB planes back.  Measured ~14.5x lower intensity MAE than the
#: structural alternative ``replicate4`` on zero-mass content (dry
#: precipitation maps to *transparent* black under replicate4 - a
#: measured out-of-distribution corner of this VAE).
DEFAULT_CHANNEL_MODE = "rgb_opaque"

#: The canonical spatial crop size (square, divisible by the VAE's 16x
#: spatial compression).
DEFAULT_PATCH_SIZE = 256

#: The Qwen-Image-2.1 VAE's spatial compression ratio.
SPATIAL_COMPRESSION = 16

#: The four physical fields of a training sample, in canonical order.
FIELD_ORDER = ("input", "input_orog", "input_sftlf", "target")

#: The fields whose latents are concatenated (in this order) into
#: ``data['input']``.
INPUT_LATENT_FIELDS = ("input", "input_orog", "input_sftlf")

#: The shipped serving configuration of the optimal codec (see the
#: vendored library's README: alpha=0.5 is the MAE-optimal compander,
#: K=64 equal-mass bins, atom dead zones sized at sigma=4, crop-adaptive
#: mixture serving with lambda=1).
DEFAULT_CODEC_CONFIG = {
    "num_bins": 64,
    "alpha": 0.5,
    "seed": 0,
    "noise_sigma": 4.0,
    "adapt": True,
    "adapt_lambda": 1.0,
}


def make_serving_codec(**overrides) -> CompanderCodec:
    """A fresh codec in the shipped serving configuration.

    One codec per field per call (never shared, never reused): the map is
    a transform in one variable's physical units, and a fresh seeded
    codec keeps every encoded sample independent and reproducible.
    """
    config = dict(DEFAULT_CODEC_CONFIG)
    config.update(overrides)
    return CompanderCodec(**config)


def assert_train_time_causal(train_time, sample_time) -> None:
    """Enforce the causality contract of codec training.

    ``train_time`` is the time step of the crop(s) fed to
    ``train_bin_edges``; ``sample_time`` is the time step of the crop
    being encoded.  Training on the future (``train_time > sample_time``)
    is a data leak and raises :class:`ValueError`; equality is allowed
    (a sample may train the codec it is itself encoded with - the
    canonical usage of the vendored library's example pipeline).
    """
    if train_time > sample_time:
        raise ValueError(
            f"causality violation: codec bin edges would be trained on "
            f"time step {train_time!s} which is AFTER the sample time "
            f"step {sample_time!s} being encoded")


def validate_patch_size(patch_size: int,
                        spatial_compression: int = SPATIAL_COMPRESSION) -> int:
    """Validate a spatial crop size (square) for the VAE + codec path.

    Raises
    ------
    ValueError
        If the size is not a positive multiple of the VAE's spatial
        compression (the encoder would silently truncate).
    """
    patch_size = int(patch_size)
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")
    if patch_size % spatial_compression != 0:
        raise ValueError(
            f"patch_size {patch_size} is not divisible by the VAE spatial "
            f"compression ratio {spatial_compression}")
    return patch_size


def _as_2d_float32(field, name: str) -> np.ndarray:
    """Validate one physical crop: float32 ndarray, (H, W) or (1, H, W),
    all finite.  Returns the (H, W) view."""
    if not isinstance(field, np.ndarray):
        raise TypeError(
            f"crop {name!r} must be a numpy.ndarray, "
            f"got {type(field).__name__}")
    if field.dtype != np.float32:
        raise TypeError(
            f"crop {name!r} dtype must be np.float32, got {field.dtype!s} "
            f"(a silently-cast dtype masks unit/scale bugs)")
    if field.ndim == 3 and field.shape[0] == 1:
        field = field[0]
    if field.ndim != 2:
        raise ValueError(
            f"crop {name!r} must be a single-channel (H, W) or (1, H, W) "
            f"array, got shape {field.shape}")
    if not np.isfinite(field).all():
        raise ValueError(
            f"crop {name!r} contains non-finite values: NaN would spread "
            f"through the VAE convolutions and poison the whole latent "
            f"(impute/zero-fill must happen at the data-loading site)")
    return field


def encode_fields_to_latents(
    runner: QwenVAERunner,
    crops: Dict[str, np.ndarray],
    *,
    sample_time: datetime,
    train_crops: Optional[Dict[str, np.ndarray]] = None,
    train_time: Optional[datetime] = None,
) -> Dict[str, np.ndarray]:
    """Encode each physical crop to its VAE latent (one codec per field).

    Parameters
    ----------
    runner:
        A :class:`QwenVAERunner` (``rgb_opaque`` in production).
    crops:
        Mapping with every key of :data:`FIELD_ORDER`; float32
        ``(H, W)``/``(1, H, W)`` finite arrays, all the same spatial
        shape.
    sample_time:
        Time step of the crops being encoded (the causality reference).
    train_crops:
        The crops that train the codecs' bin edges.  ``None`` (default)
        trains each codec on the very crop it encodes.  When given, must
        cover every field of ``crops``; shapes may differ from ``crops``
        (the production worker trains on full-domain fields).
    train_time:
        Time step of ``train_crops``; ``None`` means "same as
        ``sample_time``".  Must satisfy ``train_time <= sample_time``.

    Returns
    -------
    dict
        ``{field: (1, C, 1, h, w) float32 latent}`` for every field, the
        raw Qwen-Image-2.1 latents (C = 64 for the released VAE,
        h = H / spatial_compression).
    """
    if train_time is None:
        train_time = sample_time
    assert_train_time_causal(train_time, sample_time)

    missing = [name for name in FIELD_ORDER if name not in crops]
    if missing:
        raise KeyError(f"crops is missing the field(s) {missing}")
    fields = {name: _as_2d_float32(crops[name], name) for name in FIELD_ORDER}

    shapes = {name: f.shape for name, f in fields.items()}
    if len(set(shapes.values())) != 1:
        raise ValueError(
            f"all crops must share one spatial shape (the latents are "
            f"concatenated along the channel axis); got {shapes}")

    if train_crops is None:
        train_fields = fields
    else:
        missing = [name for name in FIELD_ORDER if name not in train_crops]
        if missing:
            raise KeyError(f"train_crops is missing the field(s) {missing}")
        train_fields = {name: _as_2d_float32(train_crops[name],
                                             f"train_crops[{name!r}]")
                        for name in FIELD_ORDER}

    # One fresh seeded codec per field: train the bin edges on the
    # (causal) training crop, then encode the field's crop.  The grey
    # images are encoded through the VAE in a single batched call.
    grey_images = []
    for name in FIELD_ORDER:
        codec = make_serving_codec()
        codec.train_bin_edges(train_fields[name])
        grey_images.append(codec.encode(fields[name]))
    latents = runner.encode_latents(np.stack(grey_images, axis=0))

    if latents.ndim != 5 or latents.shape[0] != len(FIELD_ORDER):
        raise RuntimeError(
            f"runner.encode_latents returned unexpected shape "
            f"{latents.shape}; expected ({len(FIELD_ORDER)}, C, 1, h, w)")
    return {name: latents[i:i + 1] for i, name in enumerate(FIELD_ORDER)}


def encode_training_sample(
    runner: QwenVAERunner,
    crops: Dict[str, np.ndarray],
    *,
    sample_time: datetime,
    train_crops: Optional[Dict[str, np.ndarray]] = None,
    train_time: Optional[datetime] = None,
) -> Dict[str, np.ndarray]:
    """Encode a full training sample to concatenated Qwen VAE latents.

    Returns the training-set record::

        data['input']  (1, 3C, 1, h, w) float32 = concat along the latent
                       channel axis of the latents of 'input',
                       'input_orog', 'input_sftlf' (in this order)
        data['target'] (1, C, 1, h, w)   float32 = latent of 'target'

    where ``C`` is the VAE's latent channel count (64 for the released
    Qwen-Image-2.1 VAE) and ``h, w = H/16, W/16`` for the default 256x256
    crops.  All codec bin-edge training obeys the causality contract (see
    :func:`assert_train_time_causal`); bin edges are never serialised.
    """
    latents = encode_fields_to_latents(
        runner, crops, sample_time=sample_time,
        train_crops=train_crops, train_time=train_time)

    latent_shapes = {name: lat.shape for name, lat in latents.items()}
    if len(set(latent_shapes.values())) != 1:
        raise RuntimeError(
            f"per-field latents disagree on shape, cannot concatenate: "
            f"{latent_shapes}")

    data = {
        "input": np.concatenate(
            [latents[name] for name in INPUT_LATENT_FIELDS], axis=1),
        "target": latents["target"],
    }
    for array in data.values():
        if not np.isfinite(array).all():
            raise RuntimeError(
                "latent encoding produced non-finite values; the sample "
                "must be discarded (the builder re-samples)")
    return data
