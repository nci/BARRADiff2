"""Model-level tests: structure vs checkpoint, loading, round trips, failure paths.

Three test layers so failures localize:

* **Structural** (``qwenvae`` marker): a freshly constructed random-weight
  model must match the pretrained checkpoint on every parameter in both
  name and shape, and the checkpoint's surplus keys must be *exactly* the
  predicted vestigial temporal-conv set.  A mis-named module, a wrong gamma
  shape or a swapped encoder/decoder wiring is caught without running a
  single convolution.
* **Loading**: the strict key accounting (missing keys empty; unexpected
  keys exactly the vestigial set) is tested against hand-crafted
  safetensors files including deliberately corrupt ones.
* **End-to-end** (``qwenvae`` marker): synthetic sine/cosine images through
  encode→decode must come back numerically close, with per-fixture PSNR
  floors calibrated from measured values (5+ dB margins).  The two low
  floors document *genuine model properties* measured with the pretrained
  weights: flat all-zero RGBA is an out-of-distribution corner (~7.8 dB),
  and near-Nyquist checkerboards exceed the 16x-compressed latent
  bottleneck (~17.8 dB).

The fixture-image set here mirrors :mod:`generate_fixtures`'s [0,1] RGBA
cousins (small, spectrally diverse) — physical-field end-to-end tests live
in ``test_end_to_end_fixtures.py``.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
import torch

import conftest
from optimal_codec_qwen_vae.qwen_vae import QwenImage21VAE
from optimal_codec_qwen_vae.qwen_vae.safetensors_io import (
    read_safetensors_file,
    read_safetensors_header,
)

# Batched-vs-single conv results differ by ~1e-5 due to kernel blocking;
# keep a 10x margin.
BATCH_VS_SINGLE_TOL = 1e-4

# PSNR floors (dB) for [0,1] RGBA fixture images, calibrated from measured
# values with the pretrained checkpoint on CPU; margins of 5+ dB absorb
# platform variation without masking real regressions.
_PSNR_FLOORS = {
    "smooth_low_freq_64x64": 30.0,      # measured 37.9
    "flat_white_32x32": 38.0,           # measured 46.6
    "near_midgray_32x32": 38.0,         # measured 46.1
    "saturating_48x48": 22.0,           # measured 28.1
    "alpha_ramp_64x64": 20.0,           # measured 25.6
    "high_freq_checkerboard_64x64": 12.0,  # measured 17.8 (genuine HF loss)
    "min_size_16x16": 10.0,             # measured 15.1 (single latent cell)
    "flat_black_32x32": 5.0,            # measured 7.8 (genuine OOD quirk)
}


# ----------------------------------------------------------------------
# Hand-rolled safetensors writer (spec-conformance + corruption tests)
# ----------------------------------------------------------------------

_TORCH_TO_ST = {
    torch.float32: "F32",
    torch.float64: "F64",
    torch.int64: "I64",
}


def _tensor_bytes(t: torch.Tensor) -> bytes:
    """Raw little-endian bytes of a contiguous tensor.

    Uses ``view(uint8).numpy().tobytes()`` (a C-level memcpy).  NOTE: the
    fallback ``bytes(untyped_storage())`` is a trap — torch storages do not
    implement the buffer protocol, so bytes() falls back to per-element
    Python iteration (measured ~55 s per 21 MB); keep test tensors small.
    """
    t = t.detach().cpu().contiguous()
    if t.storage_offset() != 0:
        t = t.clone()
    if t.numel() == 0:
        return b""
    return t.reshape(-1).view(torch.uint8).numpy().tobytes()


def write_safetensors(path, tensors, *,
                      metadata=None,
                      dtype_overrides=None, offset_overrides=None,
                      declared_header_length=None):
    """Hand-write a safetensors file (with optional spec violations).

    The ``*_overrides`` exist to construct *corrupt* files for failure-path
    tests: ``dtype_overrides`` writes a wrong dtype string,
    ``offset_overrides`` writes wrong data offsets, and
    ``declared_header_length`` writes a wrong 8-byte header length.
    """
    dtype_overrides = dtype_overrides or {}
    offset_overrides = offset_overrides or {}
    header: dict = {}
    blob = bytearray()
    for name, t in tensors.items():
        st_dtype = dtype_overrides.get(name) or _TORCH_TO_ST[t.dtype]
        raw = _tensor_bytes(t)
        begin, end = offset_overrides.get(
            name, (len(blob), len(blob) + len(raw)))
        header[name] = {"dtype": st_dtype, "shape": list(t.shape),
                        "data_offsets": [begin, end]}
        blob.extend(raw)
    if metadata is not None:
        header["__metadata__"] = metadata
    header_bytes = json.dumps(header).encode("utf-8")
    n = (len(header_bytes) if declared_header_length is None
         else declared_header_length)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", n))
        f.write(header_bytes)
        f.write(bytes(blob))


# ----------------------------------------------------------------------
# Fixtures: small analytic RGBA images (the [0,1] cousins of the
# physical-field fixtures; determinstic, no RNG)
# ----------------------------------------------------------------------

def _sinusoid(h, w, fx, fy, px=0.0, py=0.0):
    ys = torch.arange(h, dtype=torch.float32).div(h).view(h, 1)
    xs = torch.arange(w, dtype=torch.float32).div(w).view(1, w)
    return torch.sin(2 * torch.pi * fx * xs + px) * torch.cos(2 * torch.pi * fy * ys + py)


def _unit(f):
    return ((f + 1.0) * 0.5).clamp(0.0, 1.0)


def _rgba(rgb, alpha):
    return torch.stack([*rgb, alpha], dim=0).contiguous()


def fixture_rgba_images() -> dict[str, torch.Tensor]:
    """The standard small RGBA image set: (4, H, W) float32 in [0, 1],
    H/W divisible by 16, spectrally diverse, boundary-covering."""
    h = w = 64
    smooth = _rgba([
        _unit(_sinusoid(h, w, 1.0, 1.0) * 0.7
              + _sinusoid(h, w, 2.0, 1.0, 1.3, -0.7) * 0.3),
        _unit(_sinusoid(h, w, 1.0, 2.0, 0.5, 0.2)),
        _unit(_sinusoid(h, w, 2.0, 1.0, 2.1, 1.1)),
    ], torch.ones(h, w))
    midgray = _rgba([
        (0.5 + 0.02 * _sinusoid(32, 32, 1.0, 1.0)).clamp(0, 1),
        (0.5 + 0.02 * _sinusoid(32, 32, 1.0, 2.0, 1.0)).clamp(0, 1),
        (0.5 + 0.02 * _sinusoid(32, 32, 2.0, 1.0, 0.0, 1.0)).clamp(0, 1),
    ], torch.ones(32, 32))
    checker = _rgba([
        _unit(_sinusoid(64, 64, 32.0, 32.0)),
        _unit(_sinusoid(64, 64, 32.0, 32.0, 1.57, 1.57)),
        _unit(_sinusoid(64, 64, 16.0, 16.0, 0.0, 1.05)),
    ], torch.ones(64, 64))
    return {
        "smooth_low_freq_64x64": smooth,
        "flat_white_32x32": torch.ones(4, 32, 32),
        "flat_black_32x32": torch.zeros(4, 32, 32),
        "near_midgray_32x32": midgray,
        "saturating_48x48": _rgba([
            _unit(1.3 * _sinusoid(48, 48, 1.0, 1.0)),
            _unit(1.3 * _sinusoid(48, 48, 2.0, 1.0, 1.05, 0.0)),
            _unit(1.3 * _sinusoid(48, 48, 1.0, 2.0, 0.0, 0.63)),
        ], torch.ones(48, 48)),
        "alpha_ramp_64x64": _rgba([
            _unit(_sinusoid(64, 64, 1.0, 1.0)),
            _unit(_sinusoid(64, 64, 2.0, 1.0, 1.2, -0.5)),
            _unit(_sinusoid(64, 64, 1.0, 2.0, -1.5, 0.9)),
        ], _unit(_sinusoid(64, 64, 1.0, 1.0, 0.8, 0.8))),
        "high_freq_checkerboard_64x64": checker,
        "min_size_16x16": _rgba([
            _unit(_sinusoid(16, 16, 1.0, 1.0)),
            _unit(_sinusoid(16, 16, 1.0, 1.0, 1.57, 1.57)),
            _unit(_sinusoid(16, 16, 0.5, 0.5, 0.0, 0.79)),
        ], torch.ones(16, 16)),
    }


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = torch.mean((a - b) ** 2).item()
    if mse == 0.0:
        return float("inf")
    return -10.0 * torch.log10(torch.tensor(mse)).item()


def reconstruct(vae: QwenImage21VAE, image: torch.Tensor) -> torch.Tensor:
    """decode(encode(x)) -> [0, 1] reconstruction with the same (B,C,H,W)."""
    with torch.no_grad():
        latent = vae.encode(image)
        out = vae.decode(latent)
        return vae.postprocess_image(out)


@pytest.fixture(scope="session")
def rgba_fixtures():
    return fixture_rgba_images()


# ----------------------------------------------------------------------
# Structural parity vs the real checkpoint (marker: qwenvae)
# ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def fresh_full_model():
    """A random-weight model from the default config (module-level fixture:
    pytest turns class-scoped instance-method fixtures into errors)."""
    return QwenImage21VAE()


@pytest.fixture(scope="module")
def checkpoint_tensors():
    return read_safetensors_file(conftest.CHECKPOINT)


@pytest.mark.qwenvae
class TestModuleTreeVsCheckpoint:
    def test_every_model_parameter_exists_in_checkpoint(
            self, fresh_full_model, checkpoint_tensors):
        """All 226 model parameters must appear in the checkpoint with
        identical names.  A mis-named module or missing level is caught
        here — without running a single convolution."""
        model_sd = fresh_full_model.state_dict()
        missing = sorted(set(model_sd) - set(checkpoint_tensors))
        assert not missing, f"absent from checkpoint: {missing[:10]}"

    def test_every_model_parameter_shape_matches(
            self, fresh_full_model, checkpoint_tensors):
        model_sd = fresh_full_model.state_dict()
        mismatches = [
            (k, tuple(model_sd[k].shape), tuple(checkpoint_tensors[k].shape))
            for k in model_sd
            if tuple(model_sd[k].shape) != tuple(checkpoint_tensors[k].shape)
        ]
        assert not mismatches, f"shape mismatches: {mismatches[:10]}"

    def test_checkpoint_surplus_is_exactly_vestigial_time_convs(
            self, fresh_full_model, checkpoint_tensors):
        """The checkpoint has 238 tensors, the model 226: the 12 surplus
        entries must be *exactly* the documented never-invoked temporal
        convolutions (predicted dynamically from the module tree).  Anything
        else means the checkpoint contains parameters whose role is
        unaccounted for — i.e. an incomplete understanding of the model."""
        surplus = sorted(set(checkpoint_tensors)
                         - set(fresh_full_model.state_dict()))
        assert surplus == fresh_full_model.unused_checkpoint_keys()
        assert len(surplus) == 12
        assert all("time_conv" in k for k in surplus)

    def test_latents_stats_are_not_in_state_dict(self, fresh_full_model):
        """latents_mean/std are config data (non-persistent buffers): their
        presence in state_dict would break strict loading (2 phantom
        'missing' keys)."""
        sd = fresh_full_model.state_dict()
        assert "latents_mean" not in sd and "latents_std" not in sd


# ----------------------------------------------------------------------
# load_checkpoint (tiny model + hand-crafted files)
# ----------------------------------------------------------------------

class TestLoadCheckpoint:
    @pytest.fixture()
    def tiny_cfg(self):
        from optimal_codec_qwen_vae.qwen_vae import QwenImage21VAEConfig
        # dim_mult=[2,2]: the final level's AvgDown3D needs in % out == 0.
        return QwenImage21VAEConfig(
            base_dim=16, decoder_base_dim=16, dim_mult=[2, 2],
            temperal_downsample=[False], scale_factor_spatial=2,
            scale_factor_temporal=1,
        )

    def test_rejects_non_safetensors(self, tiny_cfg, tmp_path):
        # The released checkpoint ships as .safetensors only; a .bin path
        # is a user error that must fail with a pointer to the format.
        p = tmp_path / "model.bin"
        p.write_bytes(b"\x00")
        with pytest.raises(ValueError, match="safetensors"):
            QwenImage21VAE(tiny_cfg).load_checkpoint(p)

    def test_rejects_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            QwenImage21VAE().load_checkpoint(tmp_path / "nope.safetensors")

    def test_rejects_missing_parameters(self, tiny_cfg, tmp_path):
        # A checkpoint missing parameters the model requires must fail
        # loudly: silently loading a partial state_dict would run a
        # half-random network that produces plausible-looking garbage.
        model = QwenImage21VAE(tiny_cfg)
        sd = {k: v.clone() for k, v in model.state_dict().items()}
        dropped = sorted(sd)[0]
        del sd[dropped]
        p = tmp_path / "partial.safetensors"
        write_safetensors(p, sd)
        with pytest.raises(ValueError, match="missing parameters"):
            QwenImage21VAE(tiny_cfg).load_checkpoint(p)

    def test_rejects_unexpected_non_vestigial_parameters(
            self, tiny_cfg, tmp_path):
        # The strict accounting allows ONLY the documented vestigial keys as
        # surplus; an unexpected key means the architecture was mis-read.
        model = QwenImage21VAE(tiny_cfg)
        sd = {k: v.clone() for k, v in model.state_dict().items()}
        sd["encoder.conv_in.extra"] = torch.zeros(1)
        p = tmp_path / "extra.safetensors"
        write_safetensors(p, sd)
        with pytest.raises(ValueError, match="vestigial"):
            QwenImage21VAE(tiny_cfg).load_checkpoint(p)

    def test_accepts_exactly_vestigial_surplus(self, tiny_cfg, tmp_path):
        # Happy counterpoint: a checkpoint carrying the model's parameters
        # PLUS the predicted vestigial temporal convs loads cleanly (this is
        # the real released checkpoint's situation).
        model = QwenImage21VAE(tiny_cfg)
        sd = {k: v.clone() for k, v in model.state_dict().items()}
        for key in model.unused_checkpoint_keys():
            name, param = key.rsplit(".", 1)
            shapes = {m_name: m for m_name, m in model.named_modules()
                      if isinstance(m, object)}
            module = dict(model.named_modules())[name]
            shape = module.unused_reference_params[param]
            sd[key] = torch.zeros(shape)
        p = tmp_path / "vestigial.safetensors"
        write_safetensors(p, sd)
        loaded = QwenImage21VAE(tiny_cfg).load_checkpoint(p)
        assert isinstance(loaded, QwenImage21VAE)  # returns self for chaining

    def test_sibling_config_rebuilds_architecture(self, tiny_cfg, tmp_path):
        # A config.json next to the checkpoint may describe a *different*
        # (still supported) architecture: the loader must rebuild the module
        # tree to match before loading, not crash on shape mismatches.
        import dataclasses

        model = QwenImage21VAE(tiny_cfg)
        other_cfg = dataclasses.replace(
            tiny_cfg, base_dim=24, decoder_base_dim=24)
        other = QwenImage21VAE(other_cfg)
        sd = {k: v.clone() for k, v in other.state_dict().items()}
        p = tmp_path / "with_cfg.safetensors"
        write_safetensors(p, sd)
        (tmp_path / "config.json").write_text(json.dumps(other_cfg.to_dict()))
        loaded = QwenImage21VAE(tiny_cfg).load_checkpoint(p)
        assert loaded.config.base_dim == 24


# ----------------------------------------------------------------------
# safetensors reader (spec conformance + corruption matrix)
# ----------------------------------------------------------------------

class TestSafetensorsReader:
    def test_roundtrip_small_file(self, tmp_path):
        # The reader must reproduce a hand-written file's tensors exactly
        # (dtype, shape, values) — this is the only path by which the 1.35 GB
        # checkpoint enters the model.
        tensors = {
            "a": torch.randn(3, 4),
            "b": torch.arange(5, dtype=torch.float64),
        }
        p = tmp_path / "ok.safetensors"
        write_safetensors(p, tensors)
        out = read_safetensors_file(p)
        assert set(out) == set(tensors)
        assert torch.equal(out["a"], tensors["a"])
        assert out["b"].dtype == torch.float64

    def test_header_metadata_preserved(self, tmp_path):
        p = tmp_path / "meta.safetensors"
        write_safetensors(p, {"x": torch.zeros(1)},
                          metadata={"format": "pt"})
        header = read_safetensors_header(p)
        assert header["__metadata__"] == {"format": "pt"}

    def test_rejects_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            read_safetensors_file(tmp_path / "nope.safetensors")

    def test_rejects_too_small_file(self, tmp_path):
        p = tmp_path / "tiny.safetensors"
        p.write_bytes(b"\x01\x02")
        with pytest.raises(ValueError, match="8-byte"):
            read_safetensors_file(p)

    def test_rejects_bad_header_length(self, tmp_path):
        # A declared header length beyond the file means corruption, not a
        # safetensors file; the sanity limit catches non-safetensors inputs
        # (e.g. a pickle dumped with a .safetensors extension).
        p = tmp_path / "badlen.safetensors"
        write_safetensors(p, {"x": torch.zeros(1)},
                          declared_header_length=99)
        with pytest.raises(ValueError, match="exceeds"):
            read_safetensors_file(p)

    def test_rejects_invalid_json_header(self, tmp_path):
        p = tmp_path / "badjson.safetensors"
        with open(p, "wb") as f:
            f.write(struct.pack("<Q", 4))
            f.write(b"n{ot")
        with pytest.raises(ValueError, match="not valid UTF-8 JSON"):
            read_safetensors_file(p)

    def test_rejects_wrong_dtype_string(self, tmp_path):
        # A lying dtype header would reinterpret raw bytes as another dtype
        # — silent garbage; must fail on the span/size consistency check.
        p = tmp_path / "baddtype.safetensors"
        write_safetensors(p, {"x": torch.zeros(4)},
                          dtype_overrides={"x": "F64"})
        with pytest.raises(ValueError, match="bytes"):
            read_safetensors_file(p)

    def test_rejects_truncated_data(self, tmp_path):
        # Offsets beyond the data section: the file is truncated/corrupt.
        p = tmp_path / "trunc.safetensors"
        write_safetensors(p, {"x": torch.zeros(4)},
                          offset_overrides={"x": (0, 10_000)})
        with pytest.raises(ValueError, match="truncated|ends at"):
            read_safetensors_file(p)

    def test_rejects_overlapping_spans(self, tmp_path):
        p = tmp_path / "overlap.safetensors"
        write_safetensors(p, {"x": torch.zeros(4), "y": torch.zeros(4)},
                          offset_overrides={"x": (0, 16), "y": (8, 32)})
        with pytest.raises(ValueError, match="overlap"):
            read_safetensors_file(p)

    def test_unknown_dtype_raises(self, tmp_path):
        p = tmp_path / "dtype.safetensors"
        write_safetensors(p, {"x": torch.zeros(1)},
                          dtype_overrides={"x": "F99"})
        with pytest.raises(ValueError, match="dtype"):
            read_safetensors_file(p)


# ----------------------------------------------------------------------
# End-to-end reconstruction with the pretrained checkpoint (marker: qwenvae)
# ----------------------------------------------------------------------

@pytest.mark.qwenvae
class TestReconstructionQuality:
    @pytest.mark.parametrize("name", sorted(_PSNR_FLOORS))
    def test_source_and_reconstruction_are_numerically_close(
            self, real_vae, rgba_fixtures, name):
        """The acceptance criterion: for every fixture, decode(encode(img))
        must be numerically close to the source image.

        Why per-fixture PSNR floors: the pretrained model has very different
        reconstruction difficulty per input class (smooth ~38 dB vs
        near-Nyquist ~18 dB).  A single global threshold would either miss
        real regressions (too loose) or fail on genuine model properties
        (too tight).  Floors are calibrated with 5+ dB margins; the two low
        floors document measured model properties (see module docstring)."""
        image = rgba_fixtures[name].unsqueeze(0)
        recon = reconstruct(real_vae, image)
        value = psnr(image, recon)
        mae = (image - recon).abs().mean().item()
        assert value >= _PSNR_FLOORS[name], (
            f"{name}: PSNR {value:.2f} dB < floor {_PSNR_FLOORS[name]} dB "
            f"(MAE {mae:.4f}); reconstruction regressed")

    def test_all_fixtures_are_covered_by_thresholds(self, rgba_fixtures):
        """Guard the guard: every generated fixture must have an explicit
        threshold.  A new fixture without a floor would silently skip the
        quality gate."""
        assert set(rgba_fixtures) == set(_PSNR_FLOORS)

    def test_reconstruction_is_deterministic(self, real_vae, rgba_fixtures):
        """Same input -> bit-identical output across calls (no hidden RNG;
        dropout inert at eval).  Non-determinism would make downstream
        comparisons and caching unreliable."""
        image = rgba_fixtures["smooth_low_freq_64x64"].unsqueeze(0)
        a = reconstruct(real_vae, image)
        b = reconstruct(real_vae, image)
        assert torch.equal(a, b)

    def test_batch_equals_single_processing(self, real_vae, rgba_fixtures):
        """Batched encode/decode must agree with per-sample processing
        (within conv-kernel blocking tolerance).  A mismatch would mean
        batch statistics leak between samples."""
        names = ("smooth_low_freq_64x64", "high_freq_checkerboard_64x64",
                 "alpha_ramp_64x64")
        images = torch.stack([rgba_fixtures[n] for n in names], 0)
        with torch.no_grad():
            batched = real_vae.postprocess_image(
                real_vae.decode(real_vae.encode(images)))
            single = torch.cat(
                [real_vae.postprocess_image(
                    real_vae.decode(real_vae.encode(images[i:i + 1])))
                 for i in range(3)], 0)
        assert torch.allclose(batched, single, atol=BATCH_VS_SINGLE_TOL)


@pytest.mark.qwenvae
class TestLatentContracts:
    def test_latent_shape_and_compression(self, real_vae, rgba_fixtures):
        """Latents must be (B, 64, 1, H/16, W/16) — downstream consumers
        (the diffusion transformer, rate accounting) depend on the 16x
        compression geometry."""
        image = rgba_fixtures["smooth_low_freq_64x64"].unsqueeze(0)
        with torch.no_grad():
            latent = real_vae.encode(image)
        assert tuple(latent.shape) == (1, 64, 1, 4, 4)

    def test_latents_lie_in_expected_statistical_band(
            self, real_vae, rgba_fixtures):
        """Per-channel latent statistics must land in the neighbourhood of
        the checkpoint's latents_mean/latents_std.

        This is the preprocessing tripwire: forgetting the [0,1]->[-1,1]
        rescale (or double-applying it) shifts latents by ~17 units on these
        fixtures (measured), far outside the asserted band.  The band is
        deliberately generous because synthetic sinusoids are not natural
        images — the test asserts order-of-magnitude correctness, not
        distributional equality."""
        latents = []
        for fixture in rgba_fixtures.values():
            with torch.no_grad():
                latents.append(real_vae.encode(fixture.unsqueeze(0)))
        flat = torch.cat([l.reshape(l.shape[1], -1) for l in latents], dim=1)
        per_ch_mean = flat.mean(dim=1)
        per_ch_std = flat.std(dim=1)
        assert per_ch_mean.abs().max() < 15.0, per_ch_mean.abs().max()
        assert per_ch_std.min() > 0.3 and per_ch_std.max() < 15.0

    def test_latent_normalization_roundtrip_through_decode(
            self, real_vae, rgba_fixtures):
        """The full pipeline contract: encode -> normalize (transformer
        space) -> denormalize -> decode must equal the plain round trip
        (the transformer always detours through normalized space)."""
        image = rgba_fixtures["smooth_low_freq_64x64"].unsqueeze(0)
        with torch.no_grad():
            latent = real_vae.encode(image)
            standardized = real_vae.normalize_latents(latent)
            back = real_vae.denormalize_latents(standardized)
            direct = real_vae.postprocess_image(real_vae.decode(latent))
            detoured = real_vae.postprocess_image(real_vae.decode(back))
        assert torch.allclose(standardized,
                              real_vae.normalize_latents(back), atol=1e-4)
        assert torch.allclose(direct, detoured, atol=1e-4)

    def test_arbitrary_latent_geometry_decodes(self, real_vae):
        """Boundary counterpoint: ANY positive latent geometry must decode,
        because the pipeline decodes latents produced by the transformer
        (arbitrary H/16 x W/16 grids), not just encode outputs."""
        with torch.no_grad():
            out = real_vae.decode(torch.randn(1, 64, 1, 5, 3))
        assert tuple(out.shape) == (1, 4, 1, 80, 48)


# ----------------------------------------------------------------------
# Encode/decode failure paths (fresh random-weight model — no checkpoint)
# ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def random_vae():
    """A small randomly-initialized model (no checkpoint load): pins that
    every public method works on a fresh instance."""
    from optimal_codec_qwen_vae.qwen_vae import QwenImage21VAEConfig

    torch.manual_seed(0)
    cfg = QwenImage21VAEConfig(
        base_dim=16, decoder_base_dim=16, dim_mult=[2, 2],
        temperal_downsample=[False], scale_factor_spatial=2,
        scale_factor_temporal=1,
    )
    return QwenImage21VAE(cfg).eval()


class TestEncodeDecodeFailures:
    def test_rejects_non_tensor(self, random_vae):
        with pytest.raises(TypeError, match="torch.Tensor"):
            random_vae.encode([[0.1] * 16] * 16)

    def test_rejects_integer_dtype(self, random_vae):
        """uint8/int images (the classic [0,255] mistake) must fail loudly:
        2*x-1 would wrap around and feed noise to the encoder."""
        with pytest.raises(TypeError, match="floating"):
            random_vae.encode(
                torch.randint(0, 256, (1, 4, 16, 16), dtype=torch.uint8))

    def test_rejects_wrong_channels(self, random_vae):
        with pytest.raises(ValueError, match="4 channels"):
            random_vae.encode(torch.rand(1, 3, 16, 16))
        with pytest.raises(ValueError, match="4 channels"):
            random_vae.encode(torch.rand(1, 5, 16, 16))

    def test_rejects_bad_spatial_divisibility(self, random_vae):
        with pytest.raises(ValueError, match="divisible"):
            random_vae.encode(torch.rand(1, 4, 17, 16))

    def test_rejects_video(self, random_vae):
        """T=2 must be rejected up front: this VAE is single-frame by
        design; silently encoding only frame 0 would be data loss dressed
        as success."""
        with pytest.raises(ValueError, match="single frame"):
            random_vae.encode(torch.rand(1, 4, 2, 16, 16))

    def test_rejects_ambiguous_2d(self, random_vae):
        with pytest.raises(ValueError, match="dimensions"):
            random_vae.encode(torch.rand(16, 16))

    def test_decode_rejects_wrong_latent_channels(self, random_vae):
        with pytest.raises(ValueError, match="64 channels"):
            random_vae.decode(torch.rand(1, 4, 1, 2, 2))

    def test_decode_rejects_video_latents(self, random_vae):
        with pytest.raises(ValueError, match="single frame"):
            random_vae.decode(torch.rand(1, 64, 3, 2, 2))

    def test_decode_rejects_zero_spatial(self, random_vae):
        with pytest.raises(ValueError, match="positive"):
            random_vae.decode(torch.rand(1, 64, 1, 0, 2))

    def test_device_mismatch_raises_clear_error(self, random_vae):
        """A tensor on the wrong device must produce an actionable error
        (naming both devices) instead of a low-level torch crash — the
        failure mode every CUDA newcomer hits first.  'meta' stands in for
        a foreign device on a CPU-only machine."""
        image = torch.rand(1, 4, 16, 16, device="meta")
        with pytest.raises(ValueError, match="device"):
            random_vae.encode(image)

    def test_contract_on_random_weights(self, random_vae):
        """Happy path on a fresh instance: shapes and value ranges must hold
        regardless of weights (and this pins that no method accidentally
        requires a loaded checkpoint)."""
        with torch.no_grad():
            latent = random_vae.encode(torch.rand(1, 4, 16, 16))
            out = random_vae.decode(latent)
        assert tuple(latent.shape) == (1, 64, 1, 8, 8)
        assert tuple(out.shape) == (1, 4, 1, 16, 16)
        assert out.min() >= -1.0 and out.max() <= 1.0
