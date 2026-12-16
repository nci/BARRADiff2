"""Contract tests for :class:`CompanderCodec` (the serving codec object).

Every test pins a clause of the field↔image contract (dtype strictness, NaN
semantics, lifecycle, serialisation, adapt-mode behaviour).  A contract
asymmetry between this codec and anything that drives it would show up
downstream as a fake "codec difference" — e.g. a float64 field silently
cast by one transform but rejected by another changes the measured error
for reasons that have nothing to do with codec quality.

The streaming reservoir is cross-validated against a *sequential* reference
implementation of Vitter's Algorithm R written inside the test (same seed,
same arrival order ⇒ identical multiset): the vectorised fast path claims
exact last-write-wins-per-slot parity with the sequential algorithm, and
the climatology expert's identity rests on it.
"""

from __future__ import annotations

import io
import json

import numpy as np
import pytest

from optimal_codec_qwen_vae.codec.codec import CompanderCodec, roundtrip_tolerance


def smooth_field(seed=0, n=64):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)
    xx, yy = np.meshgrid(x, x)
    return (290.0 + 8.0 * np.exp(-((xx - .4) ** 2 + (yy - .6) ** 2) / .1)
            + rng.normal(0, .05, (n, n))).astype(np.float32)


def pr_field(seed=1, n=64, zero_frac=0.8):
    rng = np.random.default_rng(seed)
    v = np.zeros((n, n))
    wet = rng.random((n, n)) > zero_frac
    v[wet] = np.exp(rng.normal(-9.0, 2.2, size=int(wet.sum())))
    return v.astype(np.float32)


# ----------------------------------------------------------------------
# Lifecycle (happy + failure)
# ----------------------------------------------------------------------

class TestLifecycle:
    def test_untrained_raises(self):
        # The pipeline checks `codec.bin_edges is None` after training; an
        # encode that silently "works" untrained would corrupt every
        # downstream measurement.
        c = CompanderCodec()
        with pytest.raises(RuntimeError, match="not set"):
            c.encode(smooth_field())
        with pytest.raises(RuntimeError, match="not set"):
            c.decode(smooth_field())
        assert c.bin_edges is None

    def test_train_sets_bin_edges_and_returns_them(self):
        c = CompanderCodec()
        edges = c.train_bin_edges(smooth_field())
        assert isinstance(edges, np.ndarray)
        assert edges is c.bin_edges
        assert np.all(np.diff(edges) >= 0)

    def test_empty_update_keeps_edges(self):
        c = CompanderCodec()
        c.train_bin_edges(smooth_field())
        before = c.bin_edges.copy()
        c.train_bin_edges(np.full((4, 4), np.nan, dtype=np.float32))
        np.testing.assert_array_equal(c.bin_edges, before)

    def test_first_empty_training_raises(self):
        c = CompanderCodec()
        with pytest.raises(ValueError, match="no finite values"):
            c.train_bin_edges(np.array([]))

    def test_clearn_resets_everything(self):
        c = CompanderCodec()
        c.train_bin_edges(smooth_field())
        c.clearn_bin_edges()
        assert c.bin_edges is None
        with pytest.raises(RuntimeError):
            c.encode(smooth_field())
        c.clear_bin_edges()          # alias spelling must exist

    def test_reseed_determinism_after_clearn(self):
        # A cleared seeded codec behaves like a fresh one (the RNG state is
        # part of the reservoir's identity — it must reset with the rest).
        f1, f2 = smooth_field(0), pr_field(1)
        a = CompanderCodec(seed=0)
        a.train_bin_edges(f1); a.train_bin_edges(f2)
        a.clearn_bin_edges()
        a.train_bin_edges(f1); a.train_bin_edges(f2)
        b = CompanderCodec(seed=0)
        b.train_bin_edges(f1); b.train_bin_edges(f2)
        np.testing.assert_array_equal(a.bin_edges, b.bin_edges)

    def test_seed_reproducibility_across_instances(self):
        # The whole library's reproducibility rests on seed=0 determinism.
        a = CompanderCodec(seed=0)
        b = CompanderCodec(seed=0)
        for f in (smooth_field(0), pr_field(1), smooth_field(2)):
            a.train_bin_edges(f)
            b.train_bin_edges(f)
        np.testing.assert_array_equal(a.bin_edges, b.bin_edges)


# ----------------------------------------------------------------------
# dtype / shape strictness (failure paths — the field↔image contract)
# ----------------------------------------------------------------------

class TestDtypeContract:
    def _trained(self):
        c = CompanderCodec()
        c.train_bin_edges(smooth_field())
        return c

    def test_encode_rejects_non_ndarray(self):
        c = self._trained()
        with pytest.raises(TypeError, match="numpy.ndarray"):
            c.encode([1.0, 2.0])

    def test_encode_rejects_float64(self):
        # A float64 field would silently flow through with double precision
        # in some transforms and single in others — masking unit/scale bugs
        # that only surface as wrong MAE magnitudes far downstream.
        c = self._trained()
        with pytest.raises(TypeError, match="np.float32"):
            c.encode(smooth_field().astype(np.float64))

    def test_decode_rejects_float64(self):
        c = self._trained()
        with pytest.raises(TypeError, match="np.float32"):
            c.decode(np.full((4, 4), 128.0))

    def test_decode_rejects_multichannel(self):
        # The codec is single-channel; an RGB array must fail loudly or the
        # trailing axis would be silently interpreted as rows.
        c = self._trained()
        with pytest.raises(ValueError, match="single channel"):
            c.decode(np.full((4, 4, 3), 128.0, dtype=np.float32))

    def test_decode_squeezes_trailing_channel_axis(self):
        c = self._trained()
        out = c.decode(np.full((4, 4, 1), 128.0, dtype=np.float32))
        assert out.shape == (4, 4)

    def test_train_accepts_any_numeric_dtype(self):
        # NetCDF loaders decode packed ints to float64; training must accept
        # it even though encode is strict (the loader-side cast to float32
        # happens before encode).
        c = CompanderCodec()
        c.train_bin_edges(np.arange(100, dtype=np.int32))
        c.train_bin_edges(np.arange(100, dtype=np.float64) * 0.5)
        assert c.bin_edges is not None

    def test_nan_propagation(self):
        # Geophysical fill values arrive as NaN: they must survive encode
        # (so the pipeline's mask logic sees them) and decode identically.
        c = CompanderCodec()
        f = smooth_field()
        f[0, 0] = np.nan
        c.train_bin_edges(f)
        img = c.encode(f)
        assert np.isnan(img[0, 0])
        assert np.isfinite(img[1, 1])
        back = c.decode(img)
        assert np.isnan(back[0, 0])

    def test_constructor_validation(self):
        with pytest.raises(TypeError, match="num_bins"):
            CompanderCodec(True)                       # bool is not an int
        with pytest.raises(ValueError, match="num_bins"):
            CompanderCodec(0)
        with pytest.raises(ValueError, match="num_bins"):
            CompanderCodec(1.5)
        with pytest.raises(ValueError, match="alpha"):
            CompanderCodec(alpha=2.0)
        with pytest.raises(ValueError, match="reservoir_size"):
            CompanderCodec(reservoir_size=0)
        with pytest.raises(ValueError, match="noise_sigma"):
            CompanderCodec(noise_sigma=-1.0)
        with pytest.raises(ValueError, match="atom_mass_min"):
            CompanderCodec(atom_mass_min=0.0)
        with pytest.raises(ValueError, match="atom_budget_cap"):
            CompanderCodec(atom_budget_cap=1.0)
        with pytest.raises(ValueError, match="adapt_lambda"):
            CompanderCodec(adapt_lambda=1.5)
        c = CompanderCodec(64.0)                       # integral float OK
        assert c.num_bins == 64


# ----------------------------------------------------------------------
# Roundtrip control (the defect gate)
# ----------------------------------------------------------------------

class TestRoundtripControl:
    FIELDS = [
        ("smooth", lambda: smooth_field()),
        ("heavy_tail_atoms", lambda: pr_field()),
        ("lattice", lambda: np.clip(
            np.random.default_rng(3).integers(0, 101, (64, 64)),
            0, 100).astype(np.float32)),
        ("constant", lambda: np.full((16, 16), 3.25, dtype=np.float32)),
        ("huge_range", lambda: np.concatenate([
            np.full((8, 8), -1e6, dtype=np.float32),
            np.full((8, 8), 1e6, dtype=np.float32)])),
        ("tiny_range", lambda: (1.0 + np.linspace(0, 1e-7, 256)
                                ).astype(np.float32).reshape(16, 16)),
    ]

    @pytest.mark.parametrize("name,make", FIELDS, ids=[f[0] for f in FIELDS])
    def test_roundtrip_within_analytic_tolerance(self, name, make):
        # The pipeline's premise: reconstruction error is tokenizer error
        # amplified by the transform.  If the codec itself leaks error the
        # premise is falsified and every end-to-end number is unattributable.
        c = CompanderCodec()
        f = make()
        c.train_bin_edges(f)
        img = c.encode(f)
        back = c.decode(img)
        mask = np.isfinite(f) & np.isfinite(img)
        err = np.abs(f[mask].astype(np.float64) - back[mask].astype(np.float64))
        tol = roundtrip_tolerance(c)
        assert err.max() <= tol, (
            f"{name}: roundtrip error {err.max():.3e} exceeds analytic "
            f"tolerance {tol:.3e}")


# ----------------------------------------------------------------------
# Reservoir: vectorised vs sequential Algorithm R (the oracle test)
# ----------------------------------------------------------------------

def _sequential_algorithm_r(values, capacity, rng):
    """The textbook sequential reservoir sampler (the reference oracle)."""
    reservoir = []
    for i, v in enumerate(values):
        if i < capacity:
            reservoir.append(v)
        else:
            j = int(rng.integers(0, i + 1))
            if j < capacity:
                reservoir[j] = v
    return np.array(reservoir)


class TestReservoir:
    def test_matches_sequential_algorithm_r(self):
        # The vectorised ingestion claims exact last-write-wins-per-slot
        # parity with the sequential algorithm (lexsort reproduces the
        # per-slot overwrite order).  The climatology expert's identity —
        # and therefore every trained-map comparison — rests on this.
        fields = [smooth_field(0), pr_field(1), smooth_field(2),
                  pr_field(3, zero_frac=0.5)]
        capacity = 2 ** 14
        codec = CompanderCodec(num_bins=16, seed=0, reservoir_size=capacity)
        ref_rng = np.random.default_rng(0)
        ref = []
        for f in fields:
            v = np.asarray(f, dtype=np.float64).ravel()
            v = v[np.isfinite(v)]
            ref.append(_sequential_algorithm_r(v, capacity, ref_rng))
            codec.train_bin_edges(f)
        mine = codec._reservoir[:codec._n_stored]
        reference = np.concatenate(ref)[:codec._n_stored] \
            if codec._n_stored < capacity else np.concatenate(ref)
        np.testing.assert_array_equal(np.sort(mine), np.sort(reference))

    def test_reservoir_capacity_respected(self):
        # Bounded memory is a contract (training streams can be terabytes).
        c = CompanderCodec(reservoir_size=64)
        for i in range(20):
            c.train_bin_edges(np.arange(1000, dtype=np.float32) + i)
        assert c._n_stored == 64
        assert c._n_seen == 20_000

    def test_running_extremes_are_exact(self):
        # The outer physical knots are the exact running min/max — not the
        # reservoir's: out-of-range clipping is designed behaviour and its
        # bookkeeping (encode_clip fractions) depends on exact extremes.
        c = CompanderCodec()
        c.train_bin_edges(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
        c.train_bin_edges(np.array([[-5.0, 100.0]], dtype=np.float32))
        assert c.bin_edges[0] == -5.0
        assert c.bin_edges[-1] == 100.0


# ----------------------------------------------------------------------
# Adapt (crop-adaptive mixture) mode
# ----------------------------------------------------------------------

class TestAdaptMode:
    def test_adapt_encode_probes_the_crop(self):
        # Train on a climatology, encode a shifted crop: the serving map
        # must change (bin_edges reflects the blend), and decode must invert
        # the *serving* map (roundtrip exact through encode/decode).
        c = CompanderCodec(adapt=True, adapt_lambda=0.5)
        c.train_bin_edges(smooth_field(seed=0))
        trained_edges = c.bin_edges.copy()
        crop = (smooth_field(seed=1) + 15.0).astype(np.float32)  # shifted
        img = c.encode(crop)
        assert not np.array_equal(c.bin_edges, trained_edges)
        back = c.decode(img)
        mask = np.isfinite(crop)
        assert np.abs(back[mask] - crop[mask]).max() < 1e-4

    def test_adapt_lambda_zero_equals_climatology_map(self):
        # λ=0: the gate fully closed — the blend must degenerate to the
        # trained climatology map (the shipped λ is a *continuous* control).
        c0 = CompanderCodec(adapt=True, adapt_lambda=0.0)
        c1 = CompanderCodec(adapt=False)
        for f in (smooth_field(0), smooth_field(1)):
            c0.train_bin_edges(f)
            c1.train_bin_edges(f)
        c0.encode(smooth_field(2))
        np.testing.assert_array_equal(c0.bin_edges, c1.bin_edges)

    def test_adapt_lambda_one_equals_single_step_map(self):
        # λ=1: the crop expert alone — must equal a codec trained on the
        # crop only (the shipped adapt configuration).
        crop = pr_field(seed=4)
        c_ad = CompanderCodec(adapt=True, adapt_lambda=1.0)
        c_ad.train_bin_edges(smooth_field(5))     # climatology is ignored
        c_ss = CompanderCodec()
        c_ss.train_bin_edges(crop)
        c_ad.encode(crop)
        np.testing.assert_array_equal(c_ad.bin_edges, c_ss.bin_edges)

    def test_adapt_requires_training_first(self):
        c = CompanderCodec(adapt=True)
        with pytest.raises(RuntimeError, match="trained climatology"):
            c.encode(smooth_field())

    def test_adapt_with_nan_crop_still_works(self):
        # Masked-field archetype (ocean NaNs): the probe must ignore NaN
        # pixels, and the encoded NaN positions must stay NaN.
        c = CompanderCodec(adapt=True, adapt_lambda=0.7)
        c.train_bin_edges(smooth_field(0))
        crop = smooth_field(1)
        crop[:10, :] = np.nan
        img = c.encode(crop)
        assert np.isnan(img[:10, :]).all()
        back = c.decode(img)
        mask = np.isfinite(crop)
        assert np.abs(back[mask] - crop[mask]).max() < 1e-4


# ----------------------------------------------------------------------
# Serialisation (the adapt-mode side channel)
# ----------------------------------------------------------------------

class TestSerialisation:
    def _trained_codec(self):
        c = CompanderCodec()
        c.train_bin_edges(pr_field())
        return c

    def test_save_load_roundtrip_is_identity(self):
        c = self._trained_codec()
        buf = io.StringIO()
        c.save_bin_edges(buf)
        buf.seek(0)
        c2 = CompanderCodec()
        c2.load_bin_edges(buf)
        x = pr_field(seed=9)
        np.testing.assert_allclose(c2.encode(x), c.encode(x), rtol=0, atol=0)
        np.testing.assert_allclose(c2.decode(c.encode(x)),
                                   c.decode(c.encode(x)), rtol=0, atol=0)

    def test_load_rejects_bad_payloads(self):
        # The side channel is data arriving from elsewhere (a file next to
        # the latents): malformed payloads must fail loudly, not install a
        # corrupt map.
        c = self._trained_codec()
        good = io.StringIO()
        c.save_bin_edges(good)
        good.seek(0)
        payload = json.loads(good.read())

        bad = dict(payload); bad["format"] = "someone/else"
        with pytest.raises(ValueError, match="format"):
            c2 = CompanderCodec(); c2.load_bin_edges(io.StringIO(json.dumps(bad)))

        bad = dict(payload); bad["version"] = 99
        with pytest.raises(ValueError, match="version"):
            c2 = CompanderCodec(); c2.load_bin_edges(io.StringIO(json.dumps(bad)))

        with pytest.raises(ValueError, match="not valid JSON"):
            c2 = CompanderCodec(); c2.load_bin_edges(io.StringIO("{not json"))

        with pytest.raises(ValueError, match="phys"):
            c2 = CompanderCodec(); c2.load_bin_edges(io.StringIO('{"a": 1}'))

    def test_save_rejects_non_path_non_file(self):
        c = self._trained_codec()
        with pytest.raises(TypeError, match="path or file-like"):
            c.save_bin_edges(42)
        with pytest.raises(TypeError, match="path or file-like"):
            c.load_bin_edges(42)

    def test_save_untrained_raises(self):
        with pytest.raises(RuntimeError, match="not set"):
            CompanderCodec().save_bin_edges(io.StringIO())

    def test_load_clears_streaming_state(self):
        # Deployment semantics: after load, a subsequent train starts a
        # fresh stream rather than merging into the old reservoir.
        c = self._trained_codec()
        buf = io.StringIO(); c.save_bin_edges(buf); buf.seek(0)
        c2 = CompanderCodec()
        c2.load_bin_edges(buf)
        assert c2._n_seen == 0
        c2.train_bin_edges(np.array([1000.0]))
        assert c2.bin_edges[-1] == 1000.0

    def test_adapt_side_channel_size(self):
        # Documented cost: the map is ~2·num_bins floats — a tiny side
        # channel next to 65 536 pixels of latents/tokens.
        c = CompanderCodec(num_bins=64)
        c.train_bin_edges(pr_field())
        buf = io.StringIO(); c.save_bin_edges(buf)
        n_floats = 2 * c.num_bins
        assert len(json.loads(buf.getvalue())["phys"]) <= n_floats + 16

    def test_save_to_path_and_load(self, tmp_path):
        # The file-path flavour (what a serving deployment actually uses).
        c = self._trained_codec()
        p = tmp_path / "map.json"
        c.save_bin_edges(p)
        c2 = CompanderCodec()
        c2.load_bin_edges(p)
        x = pr_field(seed=11)
        np.testing.assert_array_equal(c2.encode(x), c.encode(x))
