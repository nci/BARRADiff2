"""Optimal codec × Qwen-Image-2.1 VAE: a self-contained integration library.

Two reusable cores and the glue between them:

* :mod:`optimal_codec_qwen_vae.codec` — the KKT-optimal *sqrt-density
  compander* codec between physical fields (float32, NaN = missing) and grey
  intensity images (float32, ``[0, 255]``): free intensity grid
  ``u ∝ √(mass × width)`` (MAE-optimal at α = 1/2), KKT-sized atom dead
  zones, crop-adaptive mixture serving, and the quantitative noise law with
  per-case optimality bounds.
* :mod:`optimal_codec_qwen_vae.qwen_vae` — a clean PyTorch-only
  re-implementation of the Qwen-Image-2.1 VAE (4-channel RGBA ``[0, 1]``
  images ↔ 64-channel latents, 16× spatial compression), bitwise-identical
  to the reference implementation, with a dependency-free safetensors
  reader.
* :class:`QwenVAERunner` — the grey↔RGBA bridge (``rgb_opaque`` adaptation
  by default), :func:`roundtrip_field` — the end-to-end
  field → codec encode → VAE → codec decode → field pipeline with
  source-fixed-mask scoring, and :mod:`optimal_codec_qwen_vae.barra` —
  BARRA-C2 NetCDF loading/cropping for real geophysical fields.

Device support: everything runs on CPU and CUDA; the runner auto-detects
(``"cuda" if torch.cuda.is_available() else "cpu"``).
"""

from __future__ import annotations

__version__ = "0.1.0"

# --- the optimal codec (numpy-only) ----------------------------------------
from .codec.compander import (
    INTENSITY_MAX,
    GuardSide,
    PiecewiseMonotoneMap,
    map_roundtrip_tolerance,
    validate_map,
)
from .codec.construction import (
    DEFAULT_GAP_CAP,
    DEFAULT_GAP_EPSILON,
    DEFAULT_GUARD_MIN,
    DEFAULT_MAX_ATOMS,
    WeightedSample,
    build_compander_map,
)
from .codec.codec import CompanderCodec, roundtrip_tolerance
from .codec.theory import (
    mean_slope,
    noise_injection_mae,
    predicted_noise_mae,
    z_squared_bound,
)

# --- the Qwen-Image-2.1 VAE (torch-only) ------------------------------------
from .qwen_vae.config import QwenImage21VAEConfig
from .qwen_vae.model import (
    Decoder,
    DiagonalGaussianDistribution,
    Encoder,
    QwenImage21VAE,
)
from .qwen_vae.preprocessing import (
    denormalize_latents,
    normalize_latents,
    postprocess_image,
    preprocess_image,
    rgb_to_rgba,
)
from .qwen_vae.safetensors_io import (
    read_safetensors_file,
    read_safetensors_header,
)

# --- integration -------------------------------------------------------------
from .runner import CHANNEL_MODES, DEFAULT_VAE_CKPT_PATH, QwenVAERunner
from .pipeline import RoundtripResult, roundtrip_field
from .metrics import mae, masked_mae, valid_mask

__all__ = [
    # codec
    "CompanderCodec",
    "PiecewiseMonotoneMap",
    "GuardSide",
    "INTENSITY_MAX",
    "WeightedSample",
    "build_compander_map",
    "validate_map",
    "map_roundtrip_tolerance",
    "roundtrip_tolerance",
    "mean_slope",
    "noise_injection_mae",
    "predicted_noise_mae",
    "z_squared_bound",
    "DEFAULT_GAP_CAP",
    "DEFAULT_GAP_EPSILON",
    "DEFAULT_GUARD_MIN",
    "DEFAULT_MAX_ATOMS",
    # qwen vae
    "QwenImage21VAE",
    "QwenImage21VAEConfig",
    "Encoder",
    "Decoder",
    "DiagonalGaussianDistribution",
    "preprocess_image",
    "postprocess_image",
    "normalize_latents",
    "denormalize_latents",
    "rgb_to_rgba",
    "read_safetensors_file",
    "read_safetensors_header",
    # integration
    "QwenVAERunner",
    "CHANNEL_MODES",
    "DEFAULT_VAE_CKPT_PATH",
    "RoundtripResult",
    "roundtrip_field",
    "valid_mask",
    "mae",
    "masked_mae",
    "__version__",
]
