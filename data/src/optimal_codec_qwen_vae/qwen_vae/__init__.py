"""Clean, PyTorch-only implementation of the Qwen-Image-2.1 VAE.

This subpackage re-implements the Qwen-Image-2.1 image VAE (originally
released as ``diffusers.AutoencoderKLQwenImage21``) with a single runtime
dependency: PyTorch.  It was validated bitwise-identical to the reference
implementation on every tested input (encode mode, decode, round trip,
5-D framed inputs).

Modules:
    - :mod:`.config`         -- architecture configuration (dataclass mirroring vae/config.json)
    - :mod:`.safetensors_io` -- dependency-free .safetensors reader
    - :mod:`.preprocessing`  -- value conventions: [0,1] <-> [-1,1], latent (de)normalization
    - :mod:`.blocks`         -- ported NN blocks (RMSNorm, folded-frame convs, resample, residual/attn blocks)
    - :mod:`.model`          -- Encoder, Decoder, DiagonalGaussianDistribution, QwenImage21VAE

Key facts:
    - 4-channel **RGBA** input in ``[0, 1]``, 64-channel latents, **16x**
      spatial compression (plus a vestigial frame axis), ~331M parameters.
    - ``encode`` returns the posterior *mode*; ``decode`` returns the image
      clamped to ``[-1, 1]``; preprocessing of ``[0, 1]`` inputs is built in.
    - CUDA and CPU are both supported; nothing in the code is device-specific.
"""

from __future__ import annotations

from .config import QwenImage21VAEConfig
from .model import Decoder, DiagonalGaussianDistribution, Encoder, QwenImage21VAE
from .preprocessing import (
    denormalize_latents,
    normalize_latents,
    postprocess_image,
    preprocess_image,
    rgb_to_rgba,
)
from .safetensors_io import read_safetensors_file, read_safetensors_header

__all__ = [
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
]
