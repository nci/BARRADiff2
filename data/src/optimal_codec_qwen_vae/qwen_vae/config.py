"""Architecture configuration for the Qwen-Image-2.1 VAE.

The field names and default values mirror the ``config.json`` shipped with the
pretrained checkpoint at https://huggingface.co/Qwen/Qwen-Image-2.1 (subfolder
``vae/``), which is the configuration of ``diffusers.AutoencoderKLQwenImage21``.

Design notes
------------
* Only the configuration of the *released* checkpoint is supported:

  - ``is_residual=True`` (the residual encoder/decoder architecture).  The
    reference implementation also contains a legacy non-residual code path
    (inherited from the Wan video VAE); it is unused by the released
    checkpoint and is intentionally not re-implemented here.
  - ``patch_size=None``.  The patchify/unpatchify pre-/post-processing in the
    reference only activates for a non-``None`` patch size; the released
    checkpoint does not use it.
  - ``attn_scales`` must be empty.  In the reference, ``attn_scales`` is only
    consulted on the legacy non-residual code path; with ``is_residual=True``
    it is silently ignored.  We accept the field (for config compatibility)
    and ignore it exactly like the reference does.

* ``temperal_downsample`` (sic, the upstream typo is kept for config
  compatibility) lists one flag per *downsampling* level.  The final level
  never downsamples, hence ``len(temperal_downsample) == len(dim_mult) - 1``.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Default per-channel statistics of the raw VAE latents.  These come straight
# from the released checkpoint config; the diffusion transformer consumes
# latents standardized with these values (see ``normalize_latents``).
_DEFAULT_LATENTS_MEAN: list[float] = [
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722,
    1.8873, -1.7177, -0.6510, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
    2.0210, 0.0472, 0.9320, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464,
    -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376,
    -1.0914, -1.9435, -0.2784, -1.3680, 0.4809, -0.4433, 0.3764, 0.5729,
    -2.0595, 1.0960, -1.3260, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505,
    0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
]

_DEFAULT_LATENTS_STD: list[float] = [
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.7910,
    3.0789, 3.6500, 3.9308, 3.0904, 2.8778, 3.7675, 3.7320, 5.0756,
    3.2864, 4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489,
    3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.2830, 3.5694, 4.2467,
    3.9037, 3.2947, 5.0770, 3.5075, 3.2700, 3.4767, 2.8063, 5.1125,
    3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875,
    3.9624, 4.0168, 3.5643, 4.0550, 5.5614, 4.2963, 4.4080, 3.4959,
    3.8747, 3.7608, 3.5735, 3.1490, 3.7662, 3.6746, 3.4563, 3.8161,
]

# Keys in a diffusers ``config.json`` that are metadata, not architecture.
_NON_CONFIG_KEYS = ("_class_name", "_diffusers_version")

# The reference diffusers class this configuration describes.
_REFERENCE_CLASS_NAME = "AutoencoderKLQwenImage21"


@dataclass(frozen=True)
class QwenImage21VAEConfig:
    """Architecture configuration of the Qwen-Image-2.1 VAE.

    Attributes mirror the released ``vae/config.json``.  All defaults reproduce
    that checkpoint exactly, so ``QwenImage21VAEConfig()`` is the correct
    configuration for the pretrained weights.
    """

    base_dim: int = 96
    decoder_base_dim: int | None = 144
    z_dim: int = 64
    dim_mult: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 8])
    num_res_blocks: int = 2
    attn_scales: list[float] = field(default_factory=list)
    temperal_downsample: list[bool] = field(default_factory=lambda: [False, True, True, True])
    dropout: float = 0.0
    latents_mean: list[float] = field(default_factory=lambda: list(_DEFAULT_LATENTS_MEAN))
    latents_std: list[float] = field(default_factory=lambda: list(_DEFAULT_LATENTS_STD))
    is_residual: bool = True
    in_channels: int = 4
    out_channels: int = 4
    patch_size: int | None = None
    scale_factor_temporal: int | None = 8
    scale_factor_spatial: int | None = 16

    def __post_init__(self) -> None:
        self._validate()

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #
    def _validate(self) -> None:
        """Validate the configuration invariants of the released checkpoint.

        Raises:
            TypeError: if a field has the wrong Python type.
            ValueError: if a field has an out-of-range or inconsistent value.
            NotImplementedError: for architecture variants that this clean
                implementation deliberately does not support (they are unused
                by the released Qwen-Image-2.1 checkpoint).
        """
        int_fields = (
            "base_dim", "z_dim", "num_res_blocks", "in_channels", "out_channels",
        )
        for name in int_fields:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"`{name}` must be an int, got {type(value).__name__}")
            if value <= 0:
                raise ValueError(f"`{name}` must be positive, got {value}")
        if self.decoder_base_dim is not None and (
            not isinstance(self.decoder_base_dim, int)
            or isinstance(self.decoder_base_dim, bool)
            or self.decoder_base_dim <= 0
        ):
            raise ValueError(f"`decoder_base_dim` must be a positive int or None, got {self.decoder_base_dim!r}")

        if not isinstance(self.dim_mult, list) or not all(
            isinstance(u, int) and not isinstance(u, bool) and u > 0 for u in self.dim_mult
        ):
            raise ValueError(f"`dim_mult` must be a list of positive ints, got {self.dim_mult!r}")
        if len(self.dim_mult) < 2:
            raise ValueError(f"`dim_mult` must have at least 2 levels, got {len(self.dim_mult)}")

        if not isinstance(self.temperal_downsample, list) or not all(
            isinstance(f, bool) for f in self.temperal_downsample
        ):
            raise ValueError(f"`temperal_downsample` must be a list of bools, got {self.temperal_downsample!r}")
        # One flag per level that can downsample; the final level never does.
        if len(self.temperal_downsample) != len(self.dim_mult) - 1:
            raise ValueError(
                f"`temperal_downsample` must have exactly len(dim_mult) - 1 = "
                f"{len(self.dim_mult) - 1} entries, got {len(self.temperal_downsample)}"
            )

        if not isinstance(self.dropout, (int, float)) or not 0.0 <= float(self.dropout) <= 1.0:
            raise ValueError(f"`dropout` must be in [0, 1], got {self.dropout!r}")

        for name in ("latents_mean", "latents_std"):
            values = getattr(self, name)
            if not isinstance(values, list) or not all(isinstance(v, (int, float)) for v in values):
                raise TypeError(f"`{name}` must be a list of numbers, got {type(values).__name__}")
            if len(values) != self.z_dim:
                raise ValueError(f"`{name}` must have exactly z_dim={self.z_dim} entries, got {len(values)}")
        if any(s <= 0 for s in self.latents_std):
            raise ValueError("`latents_std` entries must be strictly positive")

        if not isinstance(self.is_residual, bool):
            raise TypeError(f"`is_residual` must be a bool, got {type(self.is_residual).__name__}")
        if not self.is_residual:
            raise NotImplementedError(
                "Only the residual architecture (is_residual=True) of the released "
                "Qwen-Image-2.1 VAE checkpoint is implemented. The legacy "
                "non-residual variant exists in the reference implementation but "
                "is unused by the released checkpoint."
            )

        if self.patch_size is not None:
            raise NotImplementedError(
                f"patch_size={self.patch_size!r} is not supported: the released "
                "Qwen-Image-2.1 VAE checkpoint uses patch_size=None, so the "
                "patchify/unpatchify path is not implemented."
            )

        # `attn_scales` is only consulted by the legacy non-residual code path
        # in the reference implementation (which silently ignores it when
        # is_residual=True).  We mirror that behaviour, but reject non-list
        # garbage to catch config corruption early.
        if not isinstance(self.attn_scales, list):
            raise TypeError(f"`attn_scales` must be a list, got {type(self.attn_scales).__name__}")

        if self.scale_factor_spatial is not None:
            expected_spatial = 2 ** (len(self.dim_mult) - 1)
            if self.scale_factor_spatial != expected_spatial:
                raise ValueError(
                    f"scale_factor_spatial={self.scale_factor_spatial} is inconsistent with "
                    f"dim_mult={self.dim_mult}: every level except the last downsamples 2x, "
                    f"so the spatial compression ratio must be {expected_spatial}"
                )
        if self.scale_factor_temporal is not None:
            expected_temporal = 2 ** sum(self.temperal_downsample)
            if self.scale_factor_temporal != expected_temporal:
                raise ValueError(
                    f"scale_factor_temporal={self.scale_factor_temporal} is inconsistent with "
                    f"temperal_downsample={self.temperal_downsample}: the temporal compression "
                    f"ratio must be {expected_temporal}"
                )

    # ------------------------------------------------------------------ #
    # Derived quantities
    # ------------------------------------------------------------------ #
    @property
    def effective_decoder_base_dim(self) -> int:
        """``decoder_base_dim`` with the ``None`` fallback to ``base_dim`` applied."""
        return self.base_dim if self.decoder_base_dim is None else self.decoder_base_dim

    @property
    def spatial_compression_ratio(self) -> int:
        """Image-to-latent spatial compression ratio (H -> H / ratio)."""
        return self.scale_factor_spatial if self.scale_factor_spatial is not None else 2 ** (len(self.dim_mult) - 1)

    @property
    def arch_signature(self) -> tuple:
        """Fields that determine the module tree (not the latent statistics).

        Used by :meth:`QwenImage21VAE.load_checkpoint` to decide whether the
        module tree must be rebuilt when a new configuration is supplied.
        """
        return (
            self.base_dim,
            self.effective_decoder_base_dim,
            self.z_dim,
            tuple(self.dim_mult),
            self.num_res_blocks,
            tuple(self.temperal_downsample),
            float(self.dropout),
            self.is_residual,
            self.in_channels,
            self.out_channels,
        )

    # ------------------------------------------------------------------ #
    # (De)serialization
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        """Return the config as a JSON-serializable dict (diffusers-compatible keys)."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, strict_class_name: bool = True) -> "QwenImage21VAEConfig":
        """Build a config from a parsed ``config.json`` mapping.

        Unknown keys are ignored for forward compatibility; private keys
        (leading underscore) are metadata.  ``_class_name``, when present,
        must name the reference class, otherwise the file likely describes a
        different model family.

        Args:
            raw: Parsed JSON mapping (e.g. ``json.load`` of a ``config.json``).
            strict_class_name: Whether to reject configs whose
                ``_class_name`` names a different model class.

        Raises:
            ValueError: If the mapping is not a config for this model family.
        """
        if not isinstance(raw, dict):
            raise ValueError(f"Expected a JSON object for the config, got {type(raw).__name__}")
        class_name = raw.get("_class_name")
        if strict_class_name and class_name is not None and class_name != _REFERENCE_CLASS_NAME:
            raise ValueError(
                f"This checkpoint config describes '{class_name}', but this "
                f"implementation only supports '{_REFERENCE_CLASS_NAME}' (the "
                "Qwen-Image-2.1 VAE)."
            )
        known = {f.name for f in dataclasses.fields(cls)}
        kwargs: dict[str, Any] = {}
        for key, value in raw.items():
            if key.startswith("_") or key not in known:
                continue
            kwargs[key] = value
        return cls(**kwargs)

    @classmethod
    def from_json_file(cls, path: str | Path, *, strict_class_name: bool = True) -> "QwenImage21VAEConfig":
        """Load and validate a config from a diffusers-style ``config.json``.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            ValueError: If the file is not valid JSON or not a config for this
                model family, or if the resulting configuration is invalid or
                unsupported.
            NotImplementedError: For architecture variants that are knowingly
                not implemented (see :meth:`_validate`).
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
        try:
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Config file {path} is not valid JSON: {e}") from e
        return cls.from_dict(raw, strict_class_name=strict_class_name)
