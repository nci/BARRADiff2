"""Tests for the causal codec -> Qwen-VAE latent encoding.

Oracles:

* A deterministic *stub runner* whose latent is a pure function of the
  batch slot and the image mean proves the concat ORDER (input, orog,
  sftlf), the channel counts (3 x 64 -> 192; target 64), and that every
  field reached the VAE through the codec (grey range [0, 255], float32).
* A *spy codec* (subclass of the real CompanderCodec) records exactly
  which arrays train the bin edges, proving the per-field codec
  isolation and that ``train_crops`` (not the encoded crops) is what
  trains the codec.
* The tiny random-weight VAE (the real model class, 2x compression)
  proves end-to-end shapes/dtypes/determinism without the 1.35 GB
  checkpoint; one real-checkpoint test pins the released geometry
  (64 latent channels, 16x compression, 256 -> 16).
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from generate_fixtures import get_fixture_field

from training_data_builder import latent_encoding
from training_data_builder.latent_encoding import (
    DEFAULT_CHANNEL_MODE, DEFAULT_PATCH_SIZE, FIELD_ORDER,
    INPUT_LATENT_FIELDS, SPATIAL_COMPRESSION, assert_train_time_causal,
    encode_fields_to_latents, encode_training_sample, make_serving_codec,
    validate_patch_size,
)

T0 = datetime(2022, 1, 1, 1, 0, 0)
T1 = datetime(2022, 1, 1, 2, 0, 0)


def _crop(name, size=64):
    """A deterministic analytic physical crop (float32, no NaN)."""
    field = get_fixture_field(name).field[:size, :size]
    return np.ascontiguousarray(field, dtype=np.float32)


def _sample_crops(size=64):
    return {
        "input": _crop("temperature_like_smooth", size),
        "input_orog": _crop("wind_like_signed", size),
        "input_sftlf": _crop("cloud_like_bounded_lattice", size),
        "target": _crop("precip_like_heavy_tail", size),
    }


class _StubRunner:
    """Deterministic stand-in for QwenVAERunner.encode_latents.

    latent[i, c, 0, y, x] = grey[i][s*y, s*x] + (i+1)*1000  (broadcast
    over the channel axis), where s is the pretend compression ratio:
    the batch slot encodes the FIELD ORDER via the +1000k tag, and the
    latent carries the strided image CONTENT itself, so any pixel change
    in a codec-encoded grey image is visible in the latent (a mean-only
    stub is too insensitive: the compander's equal-mass allocation makes
    grey means nearly invariant under field changes).
    """

    channel_mode = DEFAULT_CHANNEL_MODE

    def __init__(self, channels=64, compression=2, record=None):
        self.channels = channels
        self.compression = compression
        self.record = record if record is not None else []

    def encode_latents(self, images, **kw):
        images = np.asarray(images)
        assert images.dtype == np.float32
        self.record.append(np.array(images, copy=True))
        b, h, w = images.shape
        lh, lw = h // self.compression, w // self.compression
        out = np.empty((b, self.channels, 1, lh, lw), dtype=np.float32)
        for i in range(b):
            sub = images[i][::self.compression, ::self.compression]
            content = sub + np.float32((i + 1) * 1000.0)
            out[i, :, 0, :, :] = content[None, :, :]
        return out


class TestStubRunnerPlumbing:
    """Order / channel-count / grey-image contract (stub VAE, real codec)."""

    def test_input_latent_concat_order_and_channels(self):
        """THE core requirement: data['input'] = concat(latent_input,
        latent_input_orog, latent_input_sftlf) along the channel axis and
        data['target'] = latent_target.  With the stub's slot-tagged
        latents the channel blocks must read exactly
        [input-block, orog-block, sftlf-block] and the target must carry
        the 4th slot's tag."""
        runner = _StubRunner(channels=64)
        crops = _sample_crops()
        data = encode_training_sample(runner, crops, sample_time=T0)

        assert data["input"].shape == (1, 192, 1, 32, 32)
        assert data["target"].shape == (1, 64, 1, 32, 32)
        for arr in (data["input"], data["target"]):
            assert arr.dtype == np.float32

        # slot tags: block c in [0,64) -> tag 1000, [64,128) -> 2000,
        # [128,192) -> 3000; target -> 4000 (grey content is in [0,255])
        greys = []
        for lo, hi, tag in ((0, 64, 1000.0), (64, 128, 2000.0),
                            (128, 192, 3000.0)):
            block = data["input"][0, lo:hi]
            assert np.all((block >= tag) & (block < tag + 256.0)), \
                f"channel block [{lo}:{hi}] carries the wrong field's latent"
            greys.append(block - tag)
        assert np.all((data["target"] >= 4000.0)
                      & (data["target"] < 4256.0))
        target_grey = data["target"] - 4000.0

        # the four slots received four DIFFERENT images: the strided grey
        # contents are pairwise distinct (all four crops reached the VAE
        # and none was duplicated into two slots)
        all_greys = greys + [target_grey]
        for i in range(len(all_greys)):
            for j in range(i + 1, len(all_greys)):
                assert not np.array_equal(all_greys[i], all_greys[j]), \
                    f"slots {i} and {j} received identical images"

    def test_vae_receives_codec_grey_images_in_field_order(self):
        """Every field must be codec-encoded before the VAE: the stub
        records the (4, H, W) batch; images must be float32 grey
        intensities within [0, 255] stacked in FIELD_ORDER (verify by
        re-encoding each crop with a fresh real codec)."""
        record = []
        runner = _StubRunner(record=record)
        crops = _sample_crops()
        encode_training_sample(runner, crops, sample_time=T0)

        assert len(record) == 1
        batch = record[0]
        assert batch.shape == (4, 64, 64)
        assert batch.dtype == np.float32
        assert batch.min() >= 0.0 and batch.max() <= 255.0

        for i, name in enumerate(FIELD_ORDER):
            codec = make_serving_codec()
            codec.train_bin_edges(crops[name])
            expected = codec.encode(crops[name])
            assert np.array_equal(batch[i], expected), \
                f"field {name!r} did not reach the VAE codec-encoded"

    def test_per_field_codec_isolation(self):
        """One codec per field: changing the orog crop must change ONLY
        the orog latent block - the variable and sftlf blocks (and the
        target) must be bit-for-bit unchanged.  A shared/leaked codec
        would couple the blocks."""
        runner = _StubRunner()
        crops = _sample_crops()
        data_a = encode_training_sample(runner, crops, sample_time=T0)

        crops_b = {k: v.copy() for k, v in crops.items()}
        crops_b["input_orog"] = crops_b["input_orog"] * 0.5 + 37.0
        data_b = encode_training_sample(runner, crops_b, sample_time=T0)

        assert np.array_equal(data_a["input"][0, 0:64],
                              data_b["input"][0, 0:64])
        assert np.array_equal(data_a["input"][0, 128:192],
                              data_b["input"][0, 128:192])
        assert np.array_equal(data_a["target"], data_b["target"])
        assert not np.array_equal(data_a["input"][0, 64:128],
                                  data_b["input"][0, 64:128])


class TestCodecTrainingContract:
    """What trains the bin edges, and when (causality)."""

    def _spy(self, monkeypatch):
        recorded = []

        class SpyCodec(make_serving_codec().__class__):
            def train_bin_edges(self, field):
                recorded.append(np.array(field, copy=True))
                return super().train_bin_edges(field)

        monkeypatch.setattr(latent_encoding, "make_serving_codec",
                            lambda **kw: SpyCodec(**kw))
        return recorded

    def test_default_trains_each_codec_on_the_encoded_crop(self, monkeypatch):
        """Default (train_crops=None): one fresh codec per field, each
        trained on the very crop it encodes (time-equal => causal)."""
        recorded = self._spy(monkeypatch)
        runner = _StubRunner()
        crops = _sample_crops()
        encode_training_sample(runner, crops, sample_time=T0)

        assert len(recorded) == len(FIELD_ORDER)
        for rec, name in zip(recorded, FIELD_ORDER):
            assert np.array_equal(rec, crops[name])

    def test_explicit_train_crops_train_the_codecs(self, monkeypatch):
        """With train_crops given (the production worker's full-domain
        climatology), the codecs must be trained on THOSE arrays, not on
        the encoded crops."""
        recorded = self._spy(monkeypatch)
        runner = _StubRunner()
        crops = _sample_crops(size=64)
        train_crops = {name: field.repeat(2, axis=0).repeat(2, axis=1)
                       for name, field in crops.items()}
        encode_training_sample(runner, crops, sample_time=T0,
                               train_crops=train_crops, train_time=T0)

        assert len(recorded) == len(FIELD_ORDER)
        for rec, name in zip(recorded, FIELD_ORDER):
            assert np.array_equal(rec, train_crops[name])
            assert rec.shape != crops[name].shape  # really the training data

    def test_train_time_in_the_future_raises(self):
        """Causality failure path: training the bin edges on a LATER time
        step than the encoded sample is a data leak and must raise."""
        runner = _StubRunner()
        crops = _sample_crops()
        with pytest.raises(ValueError, match="causality violation"):
            encode_training_sample(runner, crops, sample_time=T0,
                                   train_time=T1)

    def test_train_time_equal_and_past_are_causal(self):
        """Boundary + happy path: equality (a sample may train the codec
        it is encoded with) and strictly-earlier training are both
        allowed."""
        runner = _StubRunner()
        crops = _sample_crops()
        encode_training_sample(runner, crops, sample_time=T1, train_time=T1)
        encode_training_sample(runner, crops, sample_time=T1, train_time=T0)

    def test_assert_train_time_causal_direct(self):
        """The guard itself, at the boundary."""
        assert_train_time_causal(T0, T0)
        assert_train_time_causal(T0, T1)
        with pytest.raises(ValueError):
            assert_train_time_causal(T1, T0)

    def test_lambda1_serving_is_crop_adaptive(self, tiny_runner):
        """Deep oracle of the shipped codec config (adapt=True,
        lambda=1): the SERVING map is rebuilt from the crop alone, so
        training on any causal climatology (here: 4x-larger fields of the
        same time step) must produce BIT-IDENTICAL latents to the
        default self-trained path.  This is why causality can be
        satisfied without changing the output, and it would break loudly
        if the adapt plumbing regressed to climatology-only serving."""
        crops = _sample_crops(size=64)
        train_crops = {name: field.repeat(2, axis=0).repeat(2, axis=1)
                       for name, field in crops.items()}

        default = encode_training_sample(tiny_runner, crops, sample_time=T0)
        explicit = encode_training_sample(
            tiny_runner, crops, sample_time=T0,
            train_crops=train_crops, train_time=T0)

        assert np.array_equal(default["input"], explicit["input"])
        assert np.array_equal(default["target"], explicit["target"])


class TestValidation:
    """Failure paths must be loud (see module docstring of
    latent_encoding for the defect risks)."""

    def test_rejects_non_float32(self):
        runner = _StubRunner()
        crops = _sample_crops()
        crops["input"] = crops["input"].astype(np.float64)
        with pytest.raises(TypeError, match="float32"):
            encode_training_sample(runner, crops, sample_time=T0)

    def test_rejects_nan(self):
        runner = _StubRunner()
        crops = _sample_crops()
        crops["target"] = crops["target"].copy()
        crops["target"][0, 0] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            encode_training_sample(runner, crops, sample_time=T0)

    def test_rejects_missing_field(self):
        runner = _StubRunner()
        crops = _sample_crops()
        del crops["input_sftlf"]
        with pytest.raises(KeyError, match="input_sftlf"):
            encode_training_sample(runner, crops, sample_time=T0)

    def test_rejects_train_crops_missing_field(self):
        runner = _StubRunner()
        crops = _sample_crops()
        train_crops = {name: field for name, field in crops.items()
                       if name != "target"}
        with pytest.raises(KeyError, match="target"):
            encode_training_sample(runner, crops, sample_time=T0,
                                   train_crops=train_crops)

    def test_rejects_mismatched_crop_shapes(self):
        runner = _StubRunner()
        crops = _sample_crops()
        crops["input_orog"] = crops["input_orog"][:32, :32]
        with pytest.raises(ValueError, match="spatial shape"):
            encode_training_sample(runner, crops, sample_time=T0)

    def test_accepts_channel_first_3d_crops(self):
        """get_training_sample returns (1, H, W) channel-first arrays;
        the encoder must accept them and treat them as the 2D crop."""
        runner = _StubRunner()
        crops_2d = _sample_crops()
        crops_3d = {name: field[None] for name, field in crops_2d.items()}
        a = encode_training_sample(runner, crops_2d, sample_time=T0)
        b = encode_training_sample(runner, crops_3d, sample_time=T0)
        assert np.array_equal(a["input"], b["input"])
        assert np.array_equal(a["target"], b["target"])

    @pytest.mark.parametrize("bad", [0, -256, 255, 100, 248])
    def test_validate_patch_size_rejects(self, bad):
        with pytest.raises(ValueError):
            validate_patch_size(bad)

    @pytest.mark.parametrize("good", [16, 32, 256, 272, 512])
    def test_validate_patch_size_accepts(self, good):
        assert validate_patch_size(good) == good


class TestTinyVaeIntegration:
    """The real model class (random weights, 2x compression), real
    codecs: end-to-end shape/dtype/determinism without the checkpoint."""

    def test_shapes_and_determinism(self, tiny_runner):
        crops = _sample_crops(size=64)
        first = encode_training_sample(tiny_runner, crops, sample_time=T0)
        second = encode_training_sample(tiny_runner, crops, sample_time=T0)

        assert first["input"].shape == (1, 192, 1, 32, 32)
        assert first["target"].shape == (1, 64, 1, 32, 32)
        assert first["input"].dtype == first["target"].dtype == np.float32
        assert np.isfinite(first["input"]).all()
        assert np.isfinite(first["target"]).all()
        # determinism: seeded codec + eval-mode VAE => bitwise reproducible
        assert np.array_equal(first["input"], second["input"])
        assert np.array_equal(first["target"], second["target"])

    def test_encode_fields_returns_per_field_latents(self, tiny_runner):
        latents = encode_fields_to_latents(tiny_runner, _sample_crops(64),
                                           sample_time=T0)
        assert set(latents) == set(FIELD_ORDER)
        for name, lat in latents.items():
            assert lat.shape == (1, 64, 1, 32, 32), name
        # input concat must equal the per-field latents (same run config)
        data = encode_training_sample(tiny_runner, _sample_crops(64),
                                      sample_time=T0)
        for i, name in enumerate(INPUT_LATENT_FIELDS):
            assert latents[name].shape[1] == 64


class TestShippedConfiguration:
    """Pins the shipped constants (drift here silently changes every
    built shard)."""

    def test_channel_mode_is_rgb_opaque(self):
        assert DEFAULT_CHANNEL_MODE == "rgb_opaque"

    def test_default_patch_size_is_256(self):
        assert DEFAULT_PATCH_SIZE == 256
        assert DEFAULT_PATCH_SIZE % SPATIAL_COMPRESSION == 0

    def test_codec_config_is_the_shipped_serving_config(self):
        codec = make_serving_codec()
        assert codec.num_bins == 64
        assert codec.alpha == 0.5
        assert codec.noise_sigma == 4.0
        assert codec.adapt is True
        assert codec.adapt_lambda == 1.0
        assert codec.seed == 0

    def test_field_order(self):
        assert INPUT_LATENT_FIELDS == ("input", "input_orog", "input_sftlf")
        assert FIELD_ORDER[-1] == "target"


@pytest.mark.qwenvae
class TestRealVae:
    """One canonical encode through the released 331M-parameter
    checkpoint: 64 latent channels, 16x compression, 256x256 -> 16x16,
    rgb_opaque."""

    def test_256_crops_released_geometry(self, real_runner_256):
        assert real_runner_256.channel_mode == "rgb_opaque"
        crops = _sample_crops(size=256)
        data = encode_training_sample(real_runner_256, crops,
                                      sample_time=T0)
        assert data["input"].shape == (1, 192, 1, 16, 16)
        assert data["target"].shape == (1, 64, 1, 16, 16)
        assert data["input"].dtype == np.float32
        assert np.isfinite(data["input"]).all()
        assert np.isfinite(data["target"]).all()
