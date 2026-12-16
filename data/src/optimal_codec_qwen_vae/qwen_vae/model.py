"""The Qwen-Image-2.1 VAE: encoder, decoder, and the top-level model.

Ports ``QwenImage21Encoder3d``/``QwenImage21Decoder3d`` and
``AutoencoderKLQwenImage21`` from
``diffusers/models/autoencoders/autoencoder_kl_qwenimage21.py`` for the
single-frame image path of the released checkpoint.

API differences relative to the reference (all deliberate, per project scope):

* ``encode`` returns the posterior mode tensor directly (the reference wraps
  it in ``AutoencoderKLOutput(latent_dist=...)``).
* ``decode`` returns the decoded image tensor directly (the reference wraps
  it in ``DecoderOutput(sample=...)``).
* Preprocessing of ``[0, 1]`` input images (``2 * x - 1`` plus the frame
  axis) is built into ``encode``; see :mod:`.preprocessing`.
* Only plain (untiled, unsliced) encode/decode is implemented.
* Weights are loaded from a ``.safetensors`` file with a dependency-free
  reader via :meth:`QwenImage21VAE.load_checkpoint`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .blocks import (
    AttentionBlock,
    AvgDown3D,
    DupUp3D,
    ImageCausalConv3d,
    MidBlock,
    Resample,
    ResidualBlock,
    ResidualDownBlock,
    ResidualUpBlock,
    RMSNorm,
    Upsample,
)
from .config import QwenImage21VAEConfig
from .preprocessing import (
    denormalize_latents as _denormalize_latents_fn,
    normalize_latents as _normalize_latents_fn,
    postprocess_image as _postprocess_image_fn,
    preprocess_image as _preprocess_image_fn,
)
from .safetensors_io import read_safetensors_file


class Encoder(nn.Module):
    """Residual encoder of the Qwen-Image-2.1 VAE.

    Port of ``QwenImage21Encoder3d`` with ``is_residual=True`` (the only
    architecture used by the released checkpoint).  Maps
    ``(B, in_channels, 1, H, W)`` to ``(B, z_dim * 2, 1, H/16, W/16)``; the
    doubled channel count holds the mean and log-variance of the diagonal
    Gaussian posterior (see :class:`DiagonalGaussianDistribution`).
    """

    def __init__(
        self,
        in_channels: int,
        dim: int,
        z_dim: int,
        dim_mult: list[int],
        num_res_blocks: int,
        temperal_downsample: list[bool],
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.temperal_downsample = temperal_downsample
        self.nonlinearity = nn.SiLU()

        dims = [dim * u for u in [1] + dim_mult]

        self.conv_in = ImageCausalConv3d(in_channels, dims[0], 3, padding=1)

        self.down_blocks = nn.ModuleList([])
        out_dim = dims[-1]
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            self.down_blocks.append(
                ResidualDownBlock(
                    in_dim,
                    out_dim,
                    dropout,
                    num_res_blocks,
                    # The final level never downsamples (temporal or spatial).
                    temperal_downsample=temperal_downsample[i] if i != len(dim_mult) - 1 else False,
                    down_flag=i != len(dim_mult) - 1,
                )
            )

        self.mid_block = MidBlock(out_dim, dropout, num_layers=1)

        self.norm_out = RMSNorm(out_dim, images=False)
        self.conv_out = ImageCausalConv3d(out_dim, z_dim, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_in(x)
        for layer in self.down_blocks:
            x = layer(x)
        x = self.mid_block(x)
        x = self.norm_out(x)
        x = self.nonlinearity(x)
        x = self.conv_out(x)
        return x


class Decoder(nn.Module):
    """Residual decoder of the Qwen-Image-2.1 VAE.

    Port of ``QwenImage21Decoder3d`` with ``is_residual=True``.  Maps
    ``(B, z_dim, 1, h, w)`` to ``(B, out_channels, 1, 16h, 16w)``.
    """

    def __init__(
        self,
        dim: int,
        z_dim: int,
        dim_mult: list[int],
        num_res_blocks: int,
        temperal_upsample: list[bool],
        dropout: float = 0.0,
        out_channels: int = 4,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.temperal_upsample = temperal_upsample
        self.nonlinearity = nn.SiLU()

        dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]

        self.conv_in = ImageCausalConv3d(z_dim, dims[0], 3, padding=1)

        self.mid_block = MidBlock(dims[0], dropout, num_layers=1)

        self.up_blocks = nn.ModuleList([])
        out_dim = dims[-1]
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            up_flag = i != len(dim_mult) - 1
            self.up_blocks.append(
                ResidualUpBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    num_res_blocks=num_res_blocks,
                    dropout=dropout,
                    temperal_upsample=temperal_upsample[i] if up_flag else False,
                    up_flag=up_flag,
                )
            )

        self.norm_out = RMSNorm(out_dim, images=False)
        self.conv_out = ImageCausalConv3d(out_dim, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, first_chunk: bool = True) -> torch.Tensor:
        x = self.conv_in(x)
        x = self.mid_block(x)
        for up_block in self.up_blocks:
            x = up_block(x, first_chunk=first_chunk)
        x = self.norm_out(x)
        x = self.nonlinearity(x)
        x = self.conv_out(x)
        return x


class DiagonalGaussianDistribution:
    """Diagonal Gaussian posterior over latents.

    Port of ``diffusers.models.autoencoders.vae.DiagonalGaussianDistribution``
    reduced to what :meth:`QwenImage21VAE.encode` needs: the encoder emits
    ``z_dim * 2`` channels, the first ``z_dim`` of which are the posterior
    mean and the second ``z_dim`` the log-variance (clamped to ``[-30, 20]``
    as in the reference).  ``mode()`` returns the mean.
    """

    def __init__(self, parameters: torch.Tensor) -> None:
        self.parameters = parameters
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)

    def mode(self) -> torch.Tensor:
        return self.mean


class QwenImage21VAE(nn.Module):
    """Qwen-Image-2.1 image VAE (KL autoencoder) with a PyTorch-only implementation.

    The model maps 4-channel RGBA images in ``[0, 1]`` to 64-channel latents
    with 16x spatial compression and back:

    * :meth:`encode` -- image ``(B, 4, H, W)`` (or with a unit frame axis) in
      ``[0, 1]`` -> raw latent ``(B, 64, 1, H/16, W/16)`` (posterior mode).
    * :meth:`decode` -- raw latent -> image ``(B, 4, 1, 16h, 16w)`` clamped
      to ``[-1, 1]``; use :meth:`postprocess_image` (or the module-level
      function) to obtain the reconstructed image in ``[0, 1]``.
    * :meth:`load_checkpoint` -- load the pretrained weights from the
      released ``diffusion_pytorch_model.safetensors``.

    Example:
        >>> device = "cuda" if torch.cuda.is_available() else "cpu"
        >>> vae = QwenImage21VAE().load_checkpoint("vae_checkpoints/diffusion_pytorch_model.safetensors")
        >>> vae.to(device)
        >>> image = torch.rand(1, 4, 256, 256, device=device)  # float32, [0, 1]
        >>> latent = vae.encode(image)          # (1, 64, 1, 16, 16)
        >>> recon = vae.decode(latent)          # (1, 4, 1, 256, 256) in [-1, 1]
        >>> recon01 = vae.postprocess_image(recon)  # (1, 4, 256, 256) in [0, 1]
    """

    def __init__(self, config: QwenImage21VAEConfig | None = None, **overrides: Any) -> None:
        """Initialize the VAE.

        Args:
            config: Architecture configuration.  ``None`` uses the defaults,
                which match the released Qwen-Image-2.1 checkpoint exactly.
            **overrides: Field overrides applied to ``config``, e.g.
                ``QwenImage21VAE(z_dim=64)``.
        """
        super().__init__()
        if config is None:
            config = QwenImage21VAEConfig()
        if overrides:
            import dataclasses

            try:
                config = dataclasses.replace(config, **overrides)
            except TypeError as e:
                raise TypeError(f"Unknown QwenImage21VAEConfig field(s): {e}") from e
        self.config = config
        self._build_from_config(config)

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    def _build_from_config(self, config: QwenImage21VAEConfig) -> None:
        """(Re)create the module tree and latent-statistics buffers."""
        decoder_base_dim = config.effective_decoder_base_dim
        # The decoder's temporal upsampling schedule is the encoder's
        # temporal downsampling schedule reversed (as in the reference).
        temperal_upsample = list(config.temperal_downsample)[::-1]

        self.encoder = Encoder(
            in_channels=config.in_channels,
            dim=config.base_dim,
            z_dim=config.z_dim * 2,
            dim_mult=list(config.dim_mult),
            num_res_blocks=config.num_res_blocks,
            temperal_downsample=list(config.temperal_downsample),
            dropout=config.dropout,
        )
        self.quant_conv = ImageCausalConv3d(config.z_dim * 2, config.z_dim * 2, 1)
        self.post_quant_conv = ImageCausalConv3d(config.z_dim, config.z_dim, 1)
        self.decoder = Decoder(
            dim=decoder_base_dim,
            z_dim=config.z_dim,
            dim_mult=list(config.dim_mult),
            num_res_blocks=config.num_res_blocks,
            temperal_upsample=temperal_upsample,
            dropout=config.dropout,
            out_channels=config.out_channels,
        )

        # Per-channel latent statistics for (de)normalization.  Registered as
        # non-persistent buffers: they live in config.json (not in the
        # safetensors state dict), so they must not appear in state_dict().
        stats_shape = (1, config.z_dim, 1, 1, 1)
        self.register_buffer(
            "latents_mean",
            torch.tensor(config.latents_mean, dtype=torch.float32).view(stats_shape),
            persistent=False,
        )
        self.register_buffer(
            "latents_std",
            torch.tensor(config.latents_std, dtype=torch.float32).view(stats_shape),
            persistent=False,
        )

        self.spatial_compression_ratio = config.spatial_compression_ratio

    # ------------------------------------------------------------------ #
    # Introspection helpers
    # ------------------------------------------------------------------ #
    @property
    def device(self) -> torch.device:
        """Device of the model parameters."""
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        """Dtype of the model parameters."""
        return next(self.parameters()).dtype

    def unused_checkpoint_keys(self) -> list[str]:
        """Checkpoint parameter keys this model intentionally does not hold.

        The reference implementation creates temporal ``time_conv`` layers
        inside every ``Resample`` used with a ``*3d`` mode.  For single-frame
        images those convolutions are never invoked (see
        :mod:`.blocks`), so this implementation does not
        create them; the pretrained checkpoint nevertheless ships their
        parameters.  This method enumerates the exact key names (with
        shapes) the reference would have created, so that loading can assert
        that the checkpoint's surplus parameters are precisely the expected
        vestigial ones -- and nothing else.
        """
        keys: list[str] = []
        for name, module in self.named_modules():
            if isinstance(module, Resample):
                for param_name in module.unused_reference_params:
                    keys.append(f"{name}.{param_name}")
        return sorted(keys)

    # ------------------------------------------------------------------ #
    # Preprocessing conveniences (see preprocessing.py for the semantics)
    # ------------------------------------------------------------------ #
    def preprocess_image(self, image: torch.Tensor) -> torch.Tensor:
        """``[0, 1]`` image -> validated 5-D ``[-1, 1]`` VAE input."""
        return _preprocess_image_fn(
            image,
            in_channels=self.config.in_channels,
            spatial_compression_ratio=self.spatial_compression_ratio,
        )

    def postprocess_image(self, output: torch.Tensor) -> torch.Tensor:
        """Decoded ``[-1, 1]`` output -> 4-D ``[0, 1]`` image."""
        return _postprocess_image_fn(output)

    def normalize_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Raw VAE latents -> transformer-standardized latents."""
        return _normalize_latents_fn(latents, self.latents_mean, self.latents_std)

    def denormalize_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Transformer-standardized latents -> raw VAE latents."""
        return _denormalize_latents_fn(latents, self.latents_mean, self.latents_std)

    # ------------------------------------------------------------------ #
    # Encode / decode
    # ------------------------------------------------------------------ #
    def _check_device(self, name: str, tensor: torch.Tensor) -> None:
        model_device = self.device
        if tensor.device != model_device:
            raise ValueError(
                f"{name} is on device {tensor.device} but the model is on "
                f"{model_device}. Move the tensor with "
                f"`{name} = {name}.to({str(model_device)!r})` (or move the model)."
            )

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """Encode a ``[0, 1]`` image into a raw latent (posterior mode).

        Pipeline-equivalent of
        ``vae.encode(preprocessed_image).latent_dist.mode()`` from the
        Qwen-Image-2.1 pipeline, with the image preprocessing built in.

        Args:
            image: Float tensor with values in ``[0, 1]`` and shape
                ``(C, H, W)``, ``(B, C, H, W)`` or ``(B, C, 1, H, W)`` where
                ``C == 4`` (RGBA) and ``H``, ``W`` are multiples of 16.
                Float32 is the expected dtype; other float dtypes are cast
                to the model's dtype.

        Returns:
            Raw latent of shape ``(B, 64, 1, H/16, W/16)`` -- the mean of the
            diagonal Gaussian posterior, *not* standardized with
            ``latents_mean``/``latents_std`` (use :meth:`normalize_latents`
            for the transformer-facing representation).

        Raises:
            TypeError: If ``image`` is not a floating-point tensor.
            ValueError: If the shape, channel count, frame count or
                divisibility is invalid, or ``image`` is on a different
                device than the model.
        """
        if not isinstance(image, torch.Tensor):
            raise TypeError(f"image must be a torch.Tensor, got {type(image).__name__}")
        # Fail fast on a device mismatch, before any data-touching op.
        self._check_device("image", image)
        x = self.preprocess_image(image)
        x = x.to(dtype=self.dtype)
        enc = self.encoder(x)
        enc = self.quant_conv(enc)
        posterior = DiagonalGaussianDistribution(enc)
        return posterior.mode()

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode a raw latent into an image clamped to ``[-1, 1]``.

        Pipeline-equivalent of ``vae.decode(latent).sample`` from the
        Qwen-Image-2.1 pipeline.

        Args:
            latent: Raw VAE latent with shape ``(B, 64, h, w)`` or
                ``(B, 64, 1, h, w)`` (as returned by :meth:`encode`; *not*
                standardized with ``latents_mean``/``latents_std`` -- use
                :meth:`denormalize_latents` first if you are coming from the
                transformer's latent space).  Any ``h``, ``w`` >= 1 are
                allowed; the output spatial size is ``16h x 16w``.

        Returns:
            Decoded image of shape ``(B, 4, 1, 16h, 16w)`` clamped to
            ``[-1, 1]``.  Convert to ``[0, 1]`` with
            :meth:`postprocess_image`.

        Raises:
            TypeError: If ``latent`` is not a floating-point tensor.
            ValueError: If the shape, channel count or frame count is
                invalid, or ``latent`` is on a different device than the
                model.
        """
        if not isinstance(latent, torch.Tensor):
            raise TypeError(f"latent must be a torch.Tensor, got {type(latent).__name__}")
        if not latent.is_floating_point():
            raise TypeError(f"latent must have a floating-point dtype, got {latent.dtype}")
        if latent.dim() == 4:
            z = latent.unsqueeze(2)
        elif latent.dim() == 5:
            if latent.shape[2] != 1:
                raise ValueError(
                    f"latent must have a single frame (got {latent.shape[2]}); the "
                    "Qwen-Image-2.1 VAE is an image model and does not process video"
                )
            z = latent
        else:
            raise ValueError(
                f"latent must have 4 (B,z_dim,h,w) or 5 (B,z_dim,1,h,w) dimensions, "
                f"got shape {tuple(latent.shape)}"
            )
        if z.shape[1] != self.config.z_dim:
            raise ValueError(
                f"latent must have {self.config.z_dim} channels, got {z.shape[1]}"
            )
        if z.shape[-2] <= 0 or z.shape[-1] <= 0:
            raise ValueError(
                f"latent spatial dims must be positive, got h={z.shape[-2]}, w={z.shape[-1]}"
            )
        self._check_device("latent", z)

        z = z.to(dtype=self.dtype)
        z = self.post_quant_conv(z)
        out = self.decoder(z, first_chunk=True)
        out = torch.clamp(out, min=-1.0, max=1.0)
        return out

    # ------------------------------------------------------------------ #
    # Checkpoint loading
    # ------------------------------------------------------------------ #
    def load_checkpoint(self, checkpoint_file_path: str | Path) -> "QwenImage21VAE":
        """Load pretrained weights from a ``.safetensors`` checkpoint file.

        Behavior:

        * If a ``config.json`` sits next to the checkpoint file, it is parsed
          and validated; when its architecture differs from the current one,
          the module tree is rebuilt to match before loading.  Without a
          sibling ``config.json``, the current configuration is kept.
        * The state dict must cover every parameter of the model
          (``missing_keys`` must be empty).  The only checkpoint parameters
          allowed to be absent from the model are the vestigial temporal
          ``time_conv`` weights (see :meth:`unused_checkpoint_keys`); any
          other mismatch raises, so silently mis-loaded architectures are
          impossible.
        * The model is switched to ``eval()`` mode (inference default; the
          released configuration uses ``dropout=0.0`` so this is also a
          no-op numerically).

        Args:
            checkpoint_file_path: Path to the pretrained VAE checkpoint, i.e.
              the ``vae/diffusion_pytorch_model.safetensors`` file of
              ``Qwen/Qwen-Image-2.1``.  Only ``.safetensors`` is supported;
              a sibling ``config.json`` is used when present.

        Returns:
            The model itself (``self``), for chaining like
            ``vae = QwenImage21VAE().load_checkpoint(path)``.

        Raises:
            FileNotFoundError: If the checkpoint file does not exist.
            ValueError: If the file is not a ``.safetensors`` file, is
                structurally corrupt, describes a different model family
                (via ``_class_name``), or its parameters do not match the
                model exactly (modulo the documented vestigial keys).
            NotImplementedError: If a sibling config describes an
                architecture variant that is knowingly not implemented.
        """
        path = Path(checkpoint_file_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {path}")
        if path.suffix != ".safetensors":
            raise ValueError(
                f"Only .safetensors checkpoints are supported, got: {path.name}. "
                "The pretrained Qwen-Image-2.1 VAE ships as "
                "vae/diffusion_pytorch_model.safetensors."
            )

        sibling_config = path.parent / "config.json"
        if sibling_config.is_file():
            new_config = QwenImage21VAEConfig.from_json_file(sibling_config)
            if new_config.arch_signature != self.config.arch_signature:
                # Rebuild the module tree to match the checkpoint's
                # architecture, then adopt the new config wholesale.
                self._build_from_config(new_config)
            else:
                # Same architecture: refresh the latent-statistics buffers
                # (they are config data, not checkpoint parameters).
                self.latents_mean.copy_(
                    torch.tensor(new_config.latents_mean, dtype=self.latents_mean.dtype)
                        .view_as(self.latents_mean)
                )
                self.latents_std.copy_(
                    torch.tensor(new_config.latents_std, dtype=self.latents_std.dtype)
                        .view_as(self.latents_std)
                )
            self.config = new_config

        tensors = read_safetensors_file(path)

        incompatible = self.load_state_dict(tensors, strict=False)
        if incompatible.missing_keys:
            raise ValueError(
                "Checkpoint is missing parameters that the model requires: "
                f"{sorted(incompatible.missing_keys)[:10]}"
                + (" ..." if len(incompatible.missing_keys) > 10 else "")
            )
        unexpected = set(incompatible.unexpected_keys)
        expected_unused = set(self.unused_checkpoint_keys())
        if unexpected != expected_unused:
            raise ValueError(
                "Checkpoint parameters do not match the model. Expected only the "
                "documented vestigial temporal-conv keys to be unused "
                f"({sorted(expected_unused)}); got unexpected keys: "
                f"{sorted(unexpected - expected_unused)} and missing expected "
                f"vestigial keys: {sorted(expected_unused - unexpected)}."
            )

        self.eval()
        return self

    # ------------------------------------------------------------------ #
    # nn.Module bookkeeping
    # ------------------------------------------------------------------ #
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Round-trip convenience: ``postprocess_image(decode(encode(image)))``.

        Args:
            image: ``[0, 1]`` image tensor accepted by :meth:`encode`.

        Returns:
            Reconstructed image in ``[0, 1]`` with shape ``(B, C, H, W)``.
        """
        latent = self.encode(image)
        out = self.decode(latent)
        return self.postprocess_image(out)


# ---------------------------------------------------------------------- #
# Re-exports so ``from optimal_codec_qwen_vae.qwen_vae.model import ...`` covers everything.
# ---------------------------------------------------------------------- #
__all__ = [
    "QwenImage21VAE",
    "Encoder",
    "Decoder",
    "DiagonalGaussianDistribution",
]
