"""Qwen-Image-2.1 VAE inference on *grey* images: ``[0, 255]`` in, ``[0, 255]`` out.

The codec produces single-channel grey intensity images; the VAE consumes
4-channel (RGBA) images in ``[0, 1]``.  :class:`QwenVAERunner` is the bridge,
and its value conventions are bit-compatible with the classic grey→RGB
tokenizer adaptation (grey in RGB, white = +1 / black = −1 at the model
boundary, mid-grey 127.5 → 0, channel-mean back):

* encode side: intensities ``[0, 255]`` → ``/255`` → ``[0, 1]`` grey →
  RGBA per ``channel_mode`` → the VAE's internal ``2x − 1`` → ``[-1, 1]``;
* decode side: the VAE's ``[-1, 1]`` output → channel-mean grey estimate →
  ``(x + 1) / 2 · 255`` → clamp to ``[0, 255]``.

Adaptation of grey images to the 4-channel (RGBA) VAE
-----------------------------------------------------
The VAE's 4th channel is *alpha* — semantically different from the RGB
triple.  Two faithful translations of the grey→RGB replication convention
exist, selectable via ``channel_mode``:

``"rgb_opaque"`` (the default — the measured winner)
    Feed the grey image as an *opaque* RGBA image (``g, g, g, 1`` — how a
    greyscale PNG looks to an RGBA model) and average only the three
    reconstructed RGB channels back (the alpha channel carries no grey
    signal; including it would bias the estimate toward white).  A
    pre-registered geometric-mean comparison on real fields measured
    ``rgb_opaque`` at ~14.5× lower intensity MAE than ``replicate4``: the
    alternative maps zero-mass fields (dry precipitation, cloud plateaus) to
    *transparent* black — the RGBA-all-zero corner, a measured
    out-of-distribution input for this VAE (a flat all-zero RGBA image
    reconstructs at only ~7.8 dB PSNR, vs ~47 dB for flat white).  Never
    feed an all-zero RGBA image if you care about the black end.
``"replicate4"`` (the structural twin)
    Replicate the grey image into **all four** channels (``g, g, g, g``)
    and average all four reconstructed channels back — the exact arithmetic
    the 3-channel replication performs, applied to every input channel the
    model has.  Kept for sensitivity/comparison studies; it loses by a
    large measured margin on zero-mass content.

Contract (per call)
-------------------
* ``(H, W)`` or ``(B, H, W)`` float32 arrays of intensities in ``[0, 255]``
  in → same layout out, clamped to ``[0, 255]``;
* NaN pixels are replaced by ``nan_fill_value`` before the model (the model
  cannot consume NaN; score those positions against a source-fixed mask
  instead);
* square images with sides divisible by 16 (the VAE's spatial compression);
  ``expected_size`` (default 256) additionally pins the canonical crop size;
* deterministic, batched (chunked at ``batch_size``), load-once.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

__all__ = [
    "QwenVAERunner",
    "CHANNEL_MODES",
    "DEFAULT_VAE_CKPT_PATH",
]

#: The two supported grey -> RGBA adaptations (see module docstring).
CHANNEL_MODES: tuple[str, ...] = ("rgb_opaque", "replicate4")

DEFAULT_VAE_CKPT_PATH = Path(os.environ.get(
    "QWEN_VAE_CKPT_PATH",
    "/g/data/pp66/jxg900/continous_vaes/qwen_image2.1_vae_workspace/"
    "vae_checkpoints/diffusion_pytorch_model.safetensors"))


class QwenVAERunner:
    """Cached Qwen-Image-2.1 VAE + the grey-image reconstruction protocol.

    Parameters
    ----------
    ckpt_path:
        Path to ``diffusion_pytorch_model.safetensors`` (the released
        1.35 GB fp32 checkpoint).  Ignored when ``vae`` is injected
        (tests use a small random-weight model).
    channel_mode:
        ``"rgb_opaque"`` (default) or ``"replicate4"`` — see module docstring.
    device:
        ``None`` auto-detects (``"cuda"`` if available, else ``"cpu"``).
    batch_size:
        Max images per forward call (CPU memory / speed trade-off;
        reconstruction is chunked transparently).
    expected_size:
        Enforce ``H == W == expected_size`` on inputs — the canonical crop
        size is 256, and pinning it keeps malformed crops from silently
        scoring.  Pass ``None`` to accept any square size divisible by 16
        (the VAE has no fixed input resolution), e.g. for tests with small
        images.
    verbose:
        Print load / timing diagnostics to stdout.
    vae:
        A pre-built :class:`optimal_codec_qwen_vae.qwen_vae.QwenImage21VAE`
        to wrap (tests inject a tiny random-weight model; checkpoint loading
        is then skipped entirely).
    """

    def __init__(self, ckpt_path: str | os.PathLike | None = None, *,
                 channel_mode: str = "rgb_opaque",
                 device: str | None = None, batch_size: int = 2,
                 expected_size: int | None = 256, verbose: bool = True,
                 vae=None) -> None:
        import torch  # local import: keeps module import cheap for tests

        if channel_mode not in CHANNEL_MODES:
            raise ValueError(
                f"channel_mode must be one of {CHANNEL_MODES}, "
                f"got {channel_mode!r}")
        self.channel_mode = str(channel_mode)
        self.batch_size = max(1, int(batch_size))
        self.expected_size = (None if expected_size is None
                              else int(expected_size))
        self.verbose = bool(verbose)
        self.load_seconds: float | None = None

        if vae is not None:
            self.ckpt_path = None
            self._vae = vae
        else:
            self.ckpt_path = Path(ckpt_path) if ckpt_path else DEFAULT_VAE_CKPT_PATH
            if not self.ckpt_path.exists():
                raise FileNotFoundError(
                    f"Qwen-Image-2.1 VAE checkpoint not found: {self.ckpt_path} "
                    "(set QWEN_VAE_CKPT_PATH)")
            from .qwen_vae import QwenImage21VAE
            t0 = time.time()
            self._vae = QwenImage21VAE().load_checkpoint(self.ckpt_path)
            self.load_seconds = time.time() - t0

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._vae.to(self.device)
        self._vae.eval()
        self._torch = torch
        if self.verbose:
            loaded = (f" from {self.ckpt_path.name}" if self.ckpt_path
                      else " (injected model)")
            load = (f" in {self.load_seconds:.1f}s" if self.load_seconds
                    else "")
            print(f"[qwen_runner] Qwen-Image-2.1 VAE ready{loaded}{load} on "
                  f"{self.device} (channel_mode={self.channel_mode}, "
                  f"batch_size={self.batch_size})", flush=True)

    # ------------------------------------------------------------------
    # Public protocol
    # ------------------------------------------------------------------

    def reconstruct(self, images: np.ndarray, *,
                    nan_fill_value: float = 0.0) -> np.ndarray:
        """Reconstruct a batch of grey images through the VAE.

        Parameters
        ----------
        images:
            ``(B, H, W)`` (or ``(H, W)``) float32 array of intensities in
            ``[0, 255]``.  ``H == W == 256`` by default (see
            ``expected_size``).  NaNs are replaced by ``nan_fill_value``
            before the VAE.
        nan_fill_value:
            Intensity substituted for NaN pixels (0 = black, matching the
            missing-data convention).

        Returns
        -------
        numpy.ndarray
            ``(B, H, W)`` float32 intensities in ``[0, 255]`` — the
            channel-averaged reconstruction mapped back from ``[-1, 1]``.

        Raises
        ------
        TypeError / ValueError
            On non-float32 input, wrong rank, wrong spatial size,
            non-square shape, non-%16 size, or an all-NaN image.
        """
        imgs = np.asarray(images)
        if imgs.dtype != np.float32:
            raise TypeError(f"images dtype must be np.float32, got {imgs.dtype!s}")
        if imgs.ndim == 2:
            imgs = imgs[None, ...]
        if imgs.ndim != 3:
            raise ValueError(f"images must be (B, H, W), got shape {imgs.shape}")
        h, w = imgs.shape[-2:]
        if self.expected_size is not None and (h != self.expected_size
                                               or w != self.expected_size):
            raise ValueError(
                f"images must be {self.expected_size}x{self.expected_size}, "
                f"got {h}x{w}")
        if h != w:
            # Canonical crops are square; accepting non-square would let a
            # malformed crop score on one configuration but crash on another.
            raise ValueError(
                f"images must be square, got {h}x{w}")
        if h % 16 != 0:
            raise ValueError(
                f"images must be divisible by the VAE spatial compression "
                f"ratio 16, got {h}x{w}")
        if np.isnan(imgs).all(axis=(1, 2)).any():
            raise ValueError("reconstruct: at least one image is entirely NaN")

        out = np.empty(imgs.shape, dtype=np.float32)
        for start in range(0, imgs.shape[0], self.batch_size):
            chunk = imgs[start:start + self.batch_size]
            filled = np.nan_to_num(chunk, nan=nan_fill_value, posinf=255.0,
                                   neginf=0.0)
            rec = self._reconstruct_chunk(filled)
            out[start:start + self.batch_size] = rec
        return out

    # ------------------------------------------------------------------
    # Diagnostics: the latent (the VAE's "token" analog)
    # ------------------------------------------------------------------

    def encode_latents(self, images: np.ndarray, *,
                       nan_fill_value: float = 0.0) -> np.ndarray:
        """Encode grey images to raw latents ``(B, 64, 1, H/16, W/16)``.

        The latent is the continuous analog of a discrete tokenizer's
        codebook indices; exposed for rate accounting / latent-quantisation
        studies.  Same input contract as :meth:`reconstruct`` (except that
        the strict size/rank checks are delegated to the caller).
        """
        imgs = np.asarray(images)
        if imgs.dtype != np.float32:
            raise TypeError(f"images dtype must be np.float32, got {imgs.dtype!s}")
        if imgs.ndim == 2:
            imgs = imgs[None, ...]
        filled = np.nan_to_num(imgs, nan=nan_fill_value, posinf=255.0, neginf=0.0)
        outs = []
        for start in range(0, filled.shape[0], self.batch_size):
            outs.append(self._encode_chunk(filled[start:start + self.batch_size]))
        return np.concatenate(outs, axis=0)

    def decode_latents(self, latents: np.ndarray) -> np.ndarray:
        """Decode raw latents to grey images ``(B, H, W)`` in ``[0, 255]``.

        The exact value-inverse of :meth:`encode_latents` (VENDORED
        ADDITION for latent-space inference - the barradiff diffusion
        sampler produces latents that must be mapped back to grey
        without going through a source image):

        ``(B, 64, 1, h, w)`` -> VAE decode -> ``(B, 4, 1, 16h, 16w)`` in
        ``[-1, 1]`` -> grey estimate (channel mean over the channels
        that carry grey, per ``channel_mode``) -> ``(x + 1) / 2 * 255``
        -> clamp to ``[0, 255]``.

        The arithmetic is deliberately shared with
        :meth:`_reconstruct_chunk` (the same ``_grey_estimate`` and the
        same ``[-1, 1] -> [0, 255]`` back-mapping) so that
        ``decode_latents(encode_latents(imgs))`` is bit-identical to
        ``reconstruct(imgs)`` - the encode/decode protocols can never
        drift apart (that symmetry is pinned by tests).

        Parameters
        ----------
        latents:
            ``(B, C, 1, h, w)`` (or ``(B, C, h, w)``) float32 raw VAE
            latents, e.g. the output of :meth:`encode_latents` or a
            diffusion-sampled latent in the same space.  ``C`` must be
            the VAE's latent channel count.

        Returns
        -------
        numpy.ndarray
            ``(B, 16h, 16w)`` float32 intensities in ``[0, 255]``, the
            same convention :meth:`reconstruct` returns (and the input
            convention :meth:`optimal_codec_qwen_vae.codec.CompanderCodec.decode`
            expects).

        Raises
        ------
        TypeError / ValueError
            On non-float32 latents, a wrong rank, a frame axis other
            than 1, or a non-finite latent (a NaN latent decodes to a
            NaN image and would poison every downstream statistic).
        """
        z = np.asarray(latents)
        if z.dtype != np.float32:
            raise TypeError(f"latents dtype must be np.float32, got {z.dtype!s}")
        if z.ndim == 4:
            z = z[:, :, None, ...]     # accept the frame-axis-free form
        if z.ndim == 5 and z.shape[2] != 1:
            raise ValueError(
                f"latents must have a single frame (got {z.shape[2]}); the "
                f"Qwen-Image-2.1 VAE is an image model and does not process "
                f"video")
        if z.ndim != 5:
            raise ValueError(
                f"latents must be (B, C, 1, h, w) or (B, C, h, w), got "
                f"shape {np.asarray(latents).shape}")
        if not np.isfinite(z).all():
            raise ValueError(
                "latents contain non-finite values; the decode would "
                "produce a NaN image and poison every downstream "
                "statistic")
        outs = []
        for start in range(0, z.shape[0], self.batch_size):
            outs.append(self._decode_chunk(z[start:start + self.batch_size]))
        return np.concatenate(outs, axis=0)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _to_rgba(self, grey01: "np.ndarray"):
        """(B, H, W) [0,1] grey -> (B, 4, H, W) RGBA per channel_mode."""
        g = grey01[:, None, ...]                       # (B, 1, H, W)
        if self.channel_mode == "replicate4":
            return g.repeat(4, axis=1)
        # rgb_opaque: grey into RGB, fully opaque alpha plane
        alpha = np.full_like(g, 1.0)
        return np.concatenate([g.repeat(3, axis=1), alpha], axis=1)

    def _grey_estimate(self, rgba: "np.ndarray"):
        """(B, 4, H, W) reconstruction -> (B, H, W) grey estimate."""
        if self.channel_mode == "replicate4":
            return rgba.mean(axis=1)                   # all 4 carry grey
        return rgba[:, :3, ...].mean(axis=1)           # RGB only (see docstring)

    def _reconstruct_chunk(self, filled: np.ndarray) -> np.ndarray:
        torch = self._torch
        grey01 = filled.astype(np.float32) * (1.0 / 255.0)     # [0,255]->[0,1]
        rgba = self._to_rgba(grey01)
        x = torch.from_numpy(np.ascontiguousarray(rgba)).to(self.device)
        with torch.no_grad():
            latent = self._vae.encode(x)                # (B, 64, 1, h, w)
            out = self._vae.decode(latent)              # (B, 4, 1, H, W), [-1,1]
        rec = self._grey_estimate(out[:, :, 0].cpu().numpy())   # (B,H,W) [-1,1]
        # [-1,1] -> [0,1] -> [0,255]: identical arithmetic to the VAE's
        # postprocess_image (x*0.5+0.5) and to the classic back-mapping
        # (rec+1)*0.5*255.  (A first draft omitted the +1 shift and a
        # calibrated PSNR floor caught it: every image decoded to black
        # while per-channel errors looked fine.  A dedicated regression
        # test pins decode-output-0.0 -> mid-grey 127.5 forever.)
        rec = (rec + 1.0) * 0.5
        rec = rec * 255.0
        return np.clip(rec, 0.0, 255.0).astype(np.float32)

    def _decode_chunk(self, z: np.ndarray) -> np.ndarray:
        """Decode one chunk of raw latents to grey ``[0, 255]`` images.

        The decode half of :meth:`reconstruct` (VENDORED ADDITION; see
        :meth:`decode_latents`): identical ``_grey_estimate`` and
        identical ``[-1, 1] -> [0, 255]`` arithmetic as
        ``_reconstruct_chunk``, so encoding and decoding can never drift
        apart.
        """
        torch = self._torch
        x = torch.from_numpy(np.ascontiguousarray(z)).to(self.device)
        with torch.no_grad():
            out = self._vae.decode(x)            # (B, 4, 1, H, W), [-1,1]
        rec = self._grey_estimate(out[:, :, 0].cpu().numpy())   # (B,H,W)
        rec = (rec + 1.0) * 0.5
        rec = rec * 255.0
        return np.clip(rec, 0.0, 255.0).astype(np.float32)

    def _encode_chunk(self, filled: np.ndarray) -> np.ndarray:
        torch = self._torch
        grey01 = filled.astype(np.float32) * (1.0 / 255.0)
        rgba = self._to_rgba(grey01)
        x = torch.from_numpy(np.ascontiguousarray(rgba)).to(self.device)
        with torch.no_grad():
            latent = self._vae.encode(x)
        return latent.cpu().numpy()
