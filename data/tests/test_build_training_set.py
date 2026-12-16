"""Tests for the ray-parallel training-set builder.

Three layers, each with deterministic oracles:

* Unit: the zarr schema, the runtime environment (the ray working_dir
  shipping gotcha), the worker's crop/encode contract against the
  synthetic analytic trees (injected tiny VAE - no checkpoint, no ray).
* Driver loop with a *fake ray*: the real ``build_training_set`` loop
  (submit / wait / retry / NaN-resample / zarr write / JSON checkpoint)
  driven by an in-process fake actor so every branch - including the
  30-attempt abort - is reachable quickly and deterministically.
* Real ray end-to-end (marked ``ray``): the actual cluster mechanics
  (actor creation, runtime_env shipping, result transport) against the
  synthetic tree with the tiny-VAE env switch; one full-fidelity
  ``ray+barra+qwenvae`` test builds a single real sample through the
  released checkpoint and the real /g/data datasets.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr

from helpers import (apply_synth_env, find_template, pooled_channel_moments,
                     sample_query_time)
from training_data_builder import build_training_set as bts
from training_data_builder import training_data
from training_data_builder.build_training_set import (
    MAX_TASK_ATTEMPTS, VaeWorker, build_runtime_env, init_schema, main,
    make_vae_runner, resolve_spatial_compression,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Unit: the zarr schema
# ---------------------------------------------------------------------------


class TestInitSchema:
    def test_creates_input_and_target_arrays(self, tmp_path):
        """Happy path: the schema must be exactly
        input (N, 3*64, h, w) / target (N, 64, h, w), float32, one sample
        per chunk, NaN-filled (unwritten samples must read as NaN so a
        resume can tell written from unwritten slots)."""
        path = str(tmp_path / "ds.zarr")
        root = init_schema(path, num_samples=4, input_z_channels=192,
                           target_z_channels=64, H=16, W=16,
                           attrs={"var_name": "tas"})
        assert root["input"].shape == (4, 192, 16, 16)
        assert root["target"].shape == (4, 64, 16, 16)
        for arr in (root["input"], root["target"]):
            assert arr.dtype == np.float32
            assert arr.chunks == (1, arr.shape[1], 16, 16)
        assert np.isnan(root["input"][:]).all()
        assert root.attrs["var_name"] == "tas"

    def test_reopen_resizes(self, tmp_path):
        """Resume path: reopening with a larger num_samples must extend
        the arrays (keeping written data) - the template's resume
        contract."""
        path = str(tmp_path / "ds.zarr")
        init_schema(path, 2, 192, 64, 16, 16)
        with zarr.open(path, "a") as ds:
            ds["input"][0] = 1.0
        init_schema(path, 5, 192, 64, 16, 16)
        with zarr.open(path, "r") as ds:
            assert ds["input"].shape == (5, 192, 16, 16)
            assert ds["input"][0, 0, 0, 0] == 1.0        # data preserved
            assert np.isnan(ds["input"][4]).all()         # extension is NaN

    def test_written_sample_round_trips(self, tmp_path):
        """Oracle: what the driver writes must read back bit-for-bit
        (zarr + float32 + chunking must not silently corrupt latents)."""
        path = str(tmp_path / "ds.zarr")
        init_schema(path, 1, 192, 64, 16, 16)
        payload_in = np.arange(192 * 16 * 16, dtype=np.float32).reshape(
            192, 16, 16)
        payload_tgt = np.arange(64 * 16 * 16, dtype=np.float32).reshape(
            64, 16, 16)
        with zarr.open(path, "a") as ds:
            ds["input"][0] = payload_in
            ds["target"][0] = payload_tgt
        with zarr.open(path, "r") as ds:
            assert np.array_equal(ds["input"][0], payload_in)
            assert np.array_equal(ds["target"][0], payload_tgt)


# ---------------------------------------------------------------------------
# Unit: the ray runtime environment (the working_dir shipping gotcha)
# ---------------------------------------------------------------------------


class TestRuntimeEnv:
    def test_excludes_keep_heavy_dirs_from_shipping(self):
        """ray serialises EVERYTHING under working_dir to the workers;
        .git/.venv/__pycache__ (multi-GB here) must be excluded - this is
        the documented ray gotcha and a build-killing omission."""
        env = build_runtime_env(REPO_ROOT)
        assert env["working_dir"] == str(REPO_ROOT)
        for pattern in (".git", ".venv", "venv", "__pycache__"):
            assert pattern in env["excludes"]

    def test_env_vars_forward_tdb_overrides(self, monkeypatch):
        """The dataset-root overrides must reach the workers: when the
        driver connects to an existing cluster the workers do NOT
        inherit the driver's environment, so synthetic-root tests (and
        any relocated dataset) would silently read /g/data otherwise."""
        monkeypatch.setenv("TDB_BARRA2_1HR_ROOT", "/synth/barra2/1hr")
        monkeypatch.setenv("TDB_USE_TINY_VAE", "1")
        monkeypatch.setenv("IRRELEVANT", "not-forwarded")
        env = build_runtime_env(REPO_ROOT)
        assert env["env_vars"]["TDB_BARRA2_1HR_ROOT"] == "/synth/barra2/1hr"
        assert env["env_vars"]["TDB_USE_TINY_VAE"] == "1"
        assert "IRRELEVANT" not in env["env_vars"]

    def test_checkpoint_path_env_forwarding(self, monkeypatch):
        monkeypatch.setenv("QWEN_VAE_CKPT_PATH", "/some/ckpt.safetensors")
        env = build_runtime_env(REPO_ROOT)
        assert env["env_vars"]["QWEN_VAE_CKPT_PATH"] == "/some/ckpt.safetensors"


# ---------------------------------------------------------------------------
# Unit: runner factory and compression resolution
# ---------------------------------------------------------------------------


class TestRunnerFactory:
    def test_tiny_vae_switch(self, monkeypatch):
        """TDB_USE_TINY_VAE=1 must build the seeded tiny VAE runner with
        the rgb_opaque channel mode, and the compression resolution must
        agree (2 for tiny) - a mismatch would size the zarr schema wrong
        and every worker write would fail."""
        monkeypatch.setenv("TDB_USE_TINY_VAE", "1")
        assert resolve_spatial_compression() == 2
        runner = make_vae_runner()
        assert runner.channel_mode == "rgb_opaque"
        assert runner.device == "cpu"

    def test_default_compression_is_16(self, monkeypatch):
        monkeypatch.delenv("TDB_USE_TINY_VAE", raising=False)
        assert resolve_spatial_compression() == 16


# ---------------------------------------------------------------------------
# Unit: the worker (real VaeWorker, injected tiny runner, synthetic data)
# ---------------------------------------------------------------------------


class TestVaeWorker:
    def _worker(self, tiny_runner):
        return VaeWorker(runner=tiny_runner, torch_threads=1)

    def _template(self):
        return find_template(training_data.get_c2_training_pair_templates(),
                             "tas")

    def test_get_training_data_contract(self, synth_tree, monkeypatch,
                                        tiny_runner):
        """Happy path: the worker returns sample_idx passthrough, the
        concatenated input latents (1, 192, 1, h, w), the target latents
        (1, 64, 1, h, w), float32 and finite; the crop record reflects
        the (possibly clamped) window."""
        apply_synth_env(monkeypatch, synth_tree)
        monkeypatch.setenv("TDB_USE_TINY_VAE", "1")
        worker = self._worker(tiny_runner)
        tpl = self._template()
        data = worker.get_training_data(7, sample_query_time(),
                                        32, 16, 64, tpl)
        assert data["sample_idx"] == 7
        assert data["input"].shape == (1, 192, 1, 32, 32)  # 64/2 compression
        assert data["target"].shape == (1, 64, 1, 32, 32)
        assert data["input"].dtype == data["target"].dtype == np.float32
        assert np.isfinite(data["input"]).all()
        assert np.isfinite(data["target"]).all()
        assert data["crop"] == [16, 32, 64]

    def test_crop_window_clamps_at_domain_edge(self, synth_tree, monkeypatch,
                                               tiny_runner):
        """Boundary path: a crop reaching past the domain edge must shift
        inward (template semantics), never slice out of bounds."""
        apply_synth_env(monkeypatch, synth_tree)
        monkeypatch.setenv("TDB_USE_TINY_VAE", "1")
        worker = self._worker(tiny_runner)
        tpl = self._template()
        # synthetic domain 288 x 320: push both starts past the edge
        data = worker.get_training_data(0, sample_query_time(),
                                        300, 280, 64, tpl)
        hh, ww, ps = data["crop"]
        assert hh + ps <= 288 and ww + ps <= 320
        assert hh >= 0 and ww >= 0
        assert data["input"].shape == (1, 192, 1, 32, 32)

    def test_determinism(self, synth_tree, monkeypatch, tiny_runner):
        """Oracle: same task -> bitwise-identical latents (seeded codec,
        eval-mode VAE, deterministic loading); the training set must be
        reproducible from its (seed, task) metadata."""
        apply_synth_env(monkeypatch, synth_tree)
        monkeypatch.setenv("TDB_USE_TINY_VAE", "1")
        worker = self._worker(tiny_runner)
        tpl = self._template()
        a = worker.get_training_data(0, sample_query_time(), 8, 8, 64, tpl)
        b = worker.get_training_data(0, sample_query_time(), 8, 8, 64, tpl)
        assert np.array_equal(a["input"], b["input"])
        assert np.array_equal(a["target"], b["target"])

    def test_unknown_variable_template_raises(self, synth_tree, monkeypatch,
                                              tiny_runner):
        """Failure path: a bogus template fails loudly inside the worker
        (here at the target-shape probe: the file cannot be opened; the
        driver's retry loop would re-sample).  A *mapped* variable whose
        files are missing fails the same way - never silently."""
        apply_synth_env(monkeypatch, synth_tree)
        worker = self._worker(tiny_runner)
        bogus = ("/x/{era5_year}/lsrr_era5_oper_sfc_{era5_ts}.nc", None,
                 "/x/prra/latest/"
                 "prra_AUST-04_ERA5_historical_hres_BOM_BARRA-C2_v1_"
                 "1hr_{barra_ts}.nc")
        with pytest.raises(OSError):
            worker.get_training_data(0, sample_query_time(), 0, 0, 64, bogus)

    def test_patch_larger_than_domain_rejected(self, synth_tree, monkeypatch,
                                               tiny_runner):
        """Boundary path: patch_size > domain must fail before any work
        (the sampler would draw negative crop starts otherwise)."""
        apply_synth_env(monkeypatch, synth_tree)
        worker = self._worker(tiny_runner)
        tpl = self._template()
        with pytest.raises(ValueError, match="exceeds the domain"):
            worker.get_training_data(0, sample_query_time(), 0, 0, 512, tpl)


# ---------------------------------------------------------------------------
# The driver loop with a fake ray (deterministic, in-process)
# ---------------------------------------------------------------------------


class _FakeRef:
    def __init__(self, value=None, exc=None):
        self.value = value
        self.exc = exc


class _FakeActor:
    """In-process stand-in for a ray actor handle.  Delegates to a real
    VaeWorker (tiny VAE + synthetic data) with configurable failure
    injection: ``always_raise`` fails every task; ``fail_once`` fails the
    first attempt of the given sample idx; ``nan_once`` returns NaN
    latents for the first attempt of the given idx.  The injection sets
    are SHARED with the actor class: the driver round-robins over
    handles, and "fail the first attempt of idx k" must mean exactly one
    injected failure across the whole (multi-worker) cluster."""

    def __init__(self, worker, cls):
        self.worker = worker
        self.cls = cls

    class _Method:
        def __init__(self, actor):
            self.actor = actor

        def remote(self, *task_id):
            actor = self.actor
            cls = actor.cls
            idx, ts, x, y, patch_size, file_template = task_id
            cls.calls.append(task_id[:4])
            if cls.always_raise:
                return _FakeRef(exc=RuntimeError("injected failure"))
            if idx in cls.fail_once:
                cls.fail_once.discard(idx)
                return _FakeRef(exc=RuntimeError("injected one-off failure"))
            data = actor.worker.get_training_data(*task_id)
            if idx in cls.nan_once:
                cls.nan_once.discard(idx)
                data = dict(data)
                data["input"] = data["input"].copy()
                data["input"][0, 0, 0, 0, 0] = np.nan
            return _FakeRef(value=data)

    def __getattr__(self, name):
        if name == "get_training_data":
            return self._Method(self)
        raise AttributeError(name)


class _FakeActorClass:
    """Stand-in for the ray.remote(...) decorated VaeWorkerActor."""

    def __init__(self, worker, always_raise=False, fail_once=(), nan_once=()):
        self.worker = worker
        self.always_raise = always_raise
        self.fail_once = set(fail_once)
        self.nan_once = set(nan_once)
        self.calls = []          # (idx, ts, x, y) of every attempt
        self.handles = []

    def remote(self, **kwargs):
        handle = _FakeActor(self.worker, self)
        self.handles.append(handle)
        return handle


class _FakeRay:
    """The slice of the ray API the driver uses.

    ``kill`` / ``shutdown`` record their calls (with kwargs) because the
    driver's cluster-lifecycle contract depends on them: the VAE actors
    are killed before every disconnect, and an OWNED cluster is shut
    down with ``wait_for_processes=True`` (the multi-seed
    unclean-shutdown fix - see build_training_set.resolve_attach_address
    and the tests in tests/test_ray_lifecycle.py)."""

    def __init__(self, num_cpus=2):
        self.num_cpus = num_cpus
        self.inited = 0
        self.init_kwargs = None
        self.killed = []            # (actor, kwargs) of every ray.kill
        self.shutdowns = []         # kwargs of every ray.shutdown

    def init(self, **kwargs):
        self.inited += 1
        self.init_kwargs = kwargs

    def is_initialized(self):
        return self.inited > 0

    def cluster_resources(self):
        return {"CPU": self.num_cpus}

    def wait(self, obj_refs, num_returns=1):
        assert obj_refs, "ray.wait on empty pending set"
        return [obj_refs[0]], obj_refs[1:]

    def get(self, ref):
        if ref.exc is not None:
            raise ref.exc
        return ref.value

    def kill(self, actor, **kwargs):
        self.killed.append((actor, kwargs))

    def shutdown(self, **kwargs):
        self.shutdowns.append(kwargs)


@pytest.fixture()
def synth_env_tiny(synth_tree, monkeypatch):
    """Synthetic roots + tiny-VAE mode, so the driver's schema sizing
    (latent h,w = patch // 2) matches the injected tiny runner."""
    apply_synth_env(monkeypatch, synth_tree)
    monkeypatch.setenv("TDB_USE_TINY_VAE", "1")


def _argv(output_root, total, seed=0, patch=64, extra=()):
    return ["--var", "tas", "--total-samples", str(total),
            "--output-root", str(output_root), "--seed", str(seed),
            "--patch-size", str(patch),
            "--start-time", "2022-01-01T00:00:00",
            "--end-time", "2022-01-01T02:00:00",
            "--shape-probe-time", "2022-01-01T01:00:00",
            *extra]


def _setup_fake_cluster(monkeypatch, tiny_runner, num_cpus=2, **inject):
    """Install a fake in-process ray cluster + fake actor class."""
    fake_ray = _FakeRay(num_cpus=num_cpus)
    actor_class = _FakeActorClass(VaeWorker(runner=tiny_runner,
                                            torch_threads=1), **inject)
    monkeypatch.setattr(bts, "ray", fake_ray)
    monkeypatch.setattr(bts, "VaeWorkerActor", actor_class)
    return fake_ray, actor_class


def _drive(monkeypatch, tiny_runner, argv, num_cpus=2, **inject):
    """Run the real driver loop against the fake ray cluster."""
    fake_ray, actor_class = _setup_fake_cluster(monkeypatch, tiny_runner,
                                                num_cpus, **inject)
    main(argv)
    return fake_ray, actor_class


def _open_store(output_root, var="tas"):
    return zarr.open(str(Path(output_root) / "data" / var), "r")


class TestDriverLoopFakeRay:
    def test_happy_path_builds_full_shard(self, synth_env_tiny, tiny_runner,
                                          monkeypatch, tmp_path):
        """Happy path: N samples -> zarr input (N,192,h,w) / target
        (N,64,h,w) all finite (no unfilled NaN slots), one checkpointed
        idx per sample, all written sample_idx distinct."""
        out = tmp_path / "out"
        fake_ray, actor_class = _drive(monkeypatch, tiny_runner,
                                        _argv(out, total=3))
        assert fake_ray.inited == 1
        with _open_store(out) as ds:
            assert ds["input"].shape == (3, 192, 32, 32)
            assert ds["target"].shape == (3, 64, 32, 32)
            assert np.isfinite(ds["input"][:]).all()
            assert np.isfinite(ds["target"][:]).all()
            assert ds.attrs["var_name"] == "tas"
            assert ds.attrs["input_channel_layout"] == [
                "tas[0:64]", "orog[64:128]", "sftlf[128:192]"]
        checkpoint = json.loads(
            (out / "tasks" / "tas.json").read_text())
        assert len(checkpoint) == 3
        # 3 tasks, each attempted exactly once, distinct sample slots
        calls = actor_class.calls
        assert len(calls) == 3
        assert len({c[0] for c in calls}) == 3

    def test_transient_failure_is_retried(self, synth_env_tiny, tiny_runner,
                                          monkeypatch, tmp_path):
        """Failure path: a task that raises once is re-drawn (new time /
        crop under the same sample idx) and the shard still fills
        completely - one bad read must not lose a sample slot."""
        out = tmp_path / "out"
        _, actor_class = _drive(monkeypatch, tiny_runner,
                                _argv(out, total=2), fail_once=(1,))
        with _open_store(out) as ds:
            assert np.isfinite(ds["input"][:]).all()
        calls = actor_class.calls
        assert len(calls) == 3            # 2 samples + 1 injected failure
        retried_idx = [c[0] for c in calls]
        assert retried_idx.count(1) == 2  # idx 1 attempted twice
        # the re-draw really sampled a new (time, crop)
        idx1_calls = [c for c in calls if c[0] == 1]
        assert idx1_calls[0][1:] != idx1_calls[1][1:]

    def test_nan_latents_are_resampled(self, synth_env_tiny, tiny_runner,
                                       monkeypatch, tmp_path):
        """Failure path: a sample whose latents contain NaN is discarded
        and re-drawn (the template's NaN guard); the final shard must be
        NaN-free."""
        out = tmp_path / "out"
        _, actor_class = _drive(monkeypatch, tiny_runner,
                                _argv(out, total=2), nan_once=(0,))
        with _open_store(out) as ds:
            assert np.isfinite(ds["input"][:]).all()
            assert np.isfinite(ds["target"][:]).all()
        calls = actor_class.calls
        assert len(calls) == 3
        assert [c[0] for c in calls].count(0) == 2

    def test_persistent_failure_aborts_after_max_attempts(
            self, synth_env_tiny, tiny_runner, monkeypatch, tmp_path):
        """Failure path: a task that NEVER succeeds must abort the build
        after MAX_TASK_ATTEMPTS resamples instead of looping forever or
        silently producing a short shard."""
        out = tmp_path / "out"
        _, actor_class = _setup_fake_cluster(monkeypatch, tiny_runner,
                                             always_raise=True)
        with pytest.raises(Exception, match="failed too many times"):
            main(_argv(out, total=1))
        # exactly MAX_TASK_ATTEMPTS submissions, all re-draws of idx 0
        calls = actor_class.calls
        assert len(calls) == MAX_TASK_ATTEMPTS
        assert all(c[0] == 0 for c in calls)
        # and nothing was checkpointed as complete
        assert not (out / "tasks" / "tas.json").exists()

    def test_resume_extends_without_rebuilding(self, synth_env_tiny,
                                               tiny_runner, monkeypatch,
                                               tmp_path):
        """Resume path: a second run on the same output root must keep
        the previously written slots bit-for-bit (oracle: they are a pure
        function of seed+idx), grow the schema, and only execute the
        missing samples."""
        out = tmp_path / "out"
        _drive(monkeypatch, tiny_runner, _argv(out, total=2, seed=5))
        with _open_store(out) as ds:
            first_input = np.array(ds["input"][:])
            first_target = np.array(ds["target"][:])

        _, actor_class = _drive(monkeypatch, tiny_runner,
                                _argv(out, total=4, seed=5))
        with _open_store(out) as ds:
            assert ds["input"].shape == (4, 192, 32, 32)
            assert np.array_equal(ds["input"][:2], first_input)
            assert np.array_equal(ds["target"][:2], first_target)
            assert np.isfinite(ds["input"][:]).all()

        calls = actor_class.calls
        assert len(calls) == 2            # only the two missing samples
        checkpoint = json.loads((out / "tasks" / "tas.json").read_text())
        assert len(checkpoint) == 4

    def test_runtime_env_shipped_to_fake_cluster(self, synth_env_tiny,
                                                 tiny_runner, monkeypatch,
                                                 tmp_path):
        """The driver must hand its runtime_env (working_dir + excludes +
        forwarded TDB_* env) to ray.init - even on the fake cluster we
        can pin the call."""
        out = tmp_path / "out"
        fake_ray, _ = _drive(monkeypatch, tiny_runner, _argv(out, total=1))
        kwargs = fake_ray.init_kwargs
        assert kwargs["runtime_env"]["working_dir"] == str(REPO_ROOT)
        assert ".git" in kwargs["runtime_env"]["excludes"]
        assert kwargs["runtime_env"]["env_vars"]["TDB_USE_TINY_VAE"] == "1"


# ---------------------------------------------------------------------------
# The running statistics through the driver loop (fake ray)
# ---------------------------------------------------------------------------


def _stats_paths(output_root, var="tas"):
    stats_dir = Path(output_root) / "stats"
    return (stats_dir, stats_dir / f"{var}_inp.pt",
            stats_dir / f"{var}_tgt.pt")


def _assert_store_stats_match_oracle(output_root, var="tas",
                                     rtol=1e-9, atol=1e-9):
    """Open the built store and the two stats state dicts and assert the
    THE contract: the .pt files equal the pooled per-channel numpy
    mean / unbiased variance (float64 oracle) of exactly the stored
    latents, with one tracked sample per stored row."""
    with _open_store(output_root, var) as ds:
        inputs = np.array(ds["input"][:])
        targets = np.array(ds["target"][:])
    _, inp_path, tgt_path = _stats_paths(output_root, var)
    inp_sd = torch.load(inp_path, weights_only=True)
    tgt_sd = torch.load(tgt_path, weights_only=True)
    for sd, arr, channels in ((inp_sd, inputs, 192), (tgt_sd, targets, 64)):
        mean, var = pooled_channel_moments(arr)
        np.testing.assert_allclose(sd["running_mean"].numpy(), mean,
                                   rtol=rtol, atol=atol)
        np.testing.assert_allclose(sd["running_var"].numpy(), var,
                                   rtol=rtol, atol=atol)
        assert sd["running_mean"].shape == (channels,)
        assert int(sd["num_batches_tracked"]) == arr.shape[0]


class TestDriverRunningStats:
    def test_stats_files_match_numpy_oracle(self, synth_env_tiny,
                                            tiny_runner, monkeypatch,
                                            tmp_path):
        """Happy path: after a build, <output-root>/stats/<var>_inp.pt and
        <var>_tgt.pt exist beside the store and describe EXACTLY the
        stored latents: pooled per-channel mean / unbiased variance
        (1e-9 relative against the float64 numpy oracle), 192 input
        channels / 64 target channels, one tracked sample per row.
        Defect risk: downstream normalisation consumes these numbers; a
        plumbing slip at the update site (feeding the raw 5D worker
        payload, the wrong channel count, a frame-axis mixup) or the
        template's EMA-style accumulation yields plausible-but-wrong
        stats with no visible failure anywhere else in the pipeline."""
        out = tmp_path / "out"
        _drive(monkeypatch, tiny_runner, _argv(out, total=4))
        _, inp_path, tgt_path = _stats_paths(out)
        assert inp_path.is_file() and tgt_path.is_file()
        _assert_store_stats_match_oracle(out)

    def test_nan_draws_are_excluded_from_stats(self, synth_env_tiny,
                                               tiny_runner, monkeypatch,
                                               tmp_path):
        """Failure path: a NaN-poisoned draw is discarded and re-sampled
        by the driver; it must never be folded into the stats.  Defect
        risk: the resample branch runs before the accept branch - an
        update placed on the discard path (or before the NaN check)
        would make the stats describe data that is not in the store, and
        the exact oracle would still pass every other test."""
        out = tmp_path / "out"
        _drive(monkeypatch, tiny_runner, _argv(out, total=3),
               nan_once=(1,))
        _assert_store_stats_match_oracle(out)

    def test_resume_extends_stats_over_whole_dataset(self, synth_env_tiny,
                                                     tiny_runner,
                                                     monkeypatch, tmp_path):
        """Resume path: extending a build must EXTEND the stats over the
        full dataset (old + new rows), not restart them and not let the
        new samples swamp the history.  Defect risk: the template's
        BatchNorm resume decayed the loaded state with momentum 0.1, so
        a few new samples dominated the file; the exact oracle over all
        rows catches both that and a state dict that fails to round-trip
        the accumulator."""
        out = tmp_path / "out"
        _drive(monkeypatch, tiny_runner, _argv(out, total=2, seed=5))
        _, actor_class = _drive(monkeypatch, tiny_runner,
                                _argv(out, total=5, seed=5))
        # only the 3 missing samples were executed by the resumed run
        assert len(actor_class.calls) == 3
        _assert_store_stats_match_oracle(out)          # all 5 rows

    def test_missing_stats_files_are_rebuilt_from_store(
            self, synth_env_tiny, tiny_runner, monkeypatch, tmp_path):
        """Heal path: an output root whose stats files are absent (a
        pre-stats-era root, or files lost to a crash) must NOT produce
        stats covering only the newly added samples - that would
        silently misdescribe most of the dataset.  The startup
        reconciliation has to replay the stored rows first."""
        out = tmp_path / "out"
        _drive(monkeypatch, tiny_runner, _argv(out, total=3))
        shutil.rmtree(out / "stats")
        _drive(monkeypatch, tiny_runner, _argv(out, total=5))
        _assert_store_stats_match_oracle(out)          # all 5 rows

    def test_torn_checkpoint_heals_without_double_counting(
            self, synth_env_tiny, tiny_runner, monkeypatch, tmp_path):
        """Heal path: a crash between the zarr write and the checkpoint
        save leaves a stored row that the checkpoint does not list (and
        the stats have already counted it).  On resume the
        reconciliation must rebuild the stats from the store AND realign
        the checkpoint to the written rows - the task must NOT re-run
        (re-running it would fold the same sample into the stats twice;
        with the realign the counts stay exact and the row stays
        bit-for-bit)."""
        out = tmp_path / "out"
        _drive(monkeypatch, tiny_runner, _argv(out, total=3, seed=5))
        # simulate the torn state: the checkpoint is missing idx 2 while
        # the store and the stats already have it
        chk_path = out / "tasks" / "tas.json"
        chk = json.loads(chk_path.read_text())
        chk.remove(2)
        chk_path.write_text(json.dumps(chk))

        _, actor_class = _drive(monkeypatch, tiny_runner,
                                _argv(out, total=5, seed=5))
        # idx 2 was healed by realignment, not re-executed: only the two
        # genuinely missing samples ran
        assert sorted(c[0] for c in actor_class.calls) == [3, 4]
        assert json.loads(chk_path.read_text()) == [0, 1, 2, 3, 4]
        _assert_store_stats_match_oracle(out)          # exactly 5 rows

    def test_shrunk_schema_self_heals(self, synth_env_tiny, tiny_runner,
                                      monkeypatch, tmp_path):
        """Boundary path: resuming with a SMALLER --total-samples
        truncates the store; the stats must not keep describing the
        deleted rows, and the stale checkpoint entries beyond the new
        row count must be dropped (otherwise the sampler would try to
        resample into rows that no longer exist)."""
        out = tmp_path / "out"
        _drive(monkeypatch, tiny_runner, _argv(out, total=4))
        _, actor_class = _drive(monkeypatch, tiny_runner,
                                _argv(out, total=2))
        with _open_store(out) as ds:
            assert ds["input"].shape[0] == 2
        assert actor_class.calls == []                  # nothing re-run
        assert json.loads((out / "tasks" / "tas.json").read_text()) \
            == [0, 1]
        _assert_store_stats_match_oracle(out)           # the 2 kept rows


# ---------------------------------------------------------------------------
# Real ray end-to-end (marked: boots an actual local cluster)
# ---------------------------------------------------------------------------


@pytest.mark.ray
class TestRealRayEndToEnd:
    def test_synthetic_build_and_resume(self, synth_tree, monkeypatch,
                                        tmp_path):
        """Full-fidelity cluster mechanics (actor creation, working_dir
        upload, result transport, env forwarding to worker processes)
        against the analytic tree with the tiny-VAE switch: 2 samples,
        then extend to 4 on the same root - the first 2 slots must be
        bit-for-bit stable across runs (the whole pipeline is a
        deterministic function of seed + task)."""
        apply_synth_env(monkeypatch, synth_tree)
        monkeypatch.setenv("TDB_USE_TINY_VAE", "1")

        out = tmp_path / "out"
        main(_argv(out, total=2, seed=5))
        with _open_store(out) as ds:
            first_input = np.array(ds["input"][:])
            assert np.isfinite(first_input).all()

        main(_argv(out, total=4, seed=5))
        with _open_store(out) as ds:
            assert ds["input"].shape == (4, 192, 32, 32)
            assert np.array_equal(ds["input"][:2], first_input)
            assert np.isfinite(ds["input"][:]).all()
            assert np.isfinite(ds["target"][:]).all()

    @pytest.mark.barra
    @pytest.mark.qwenvae
    def test_one_real_sample_full_pipeline(self, monkeypatch, tmp_path):
        """THE full-fidelity path: released 1.35 GB checkpoint, real
        ERA5 + BARRA-C2 + fx files, 256x256 crops, rgb_opaque, causal
        codec training - one sample through the actual ray cluster.
        Asserts the released geometry end to end: input
        (1, 192, 16, 16), target (1, 64, 16, 16), finite, and the zarr
        attrs carry the concat layout."""
        for var in ("TDB_BARRA2_1HR_ROOT", "TDB_BARRA2_FX_ROOT",
                    "TDB_ERA5_SINGLE_LEVELS_ROOT",
                    "TDB_ERA5_PRESSURE_LEVELS_ROOT",
                    "TDB_USE_TINY_VAE"):
            monkeypatch.delenv(var, raising=False)

        out = tmp_path / "out-real"
        argv = ["--var", "tas", "--total-samples", "1",
                "--output-root", str(out), "--max-workers", "1",
                "--start-time", "2022-01-01T01:00:00",
                "--end-time", "2022-01-01T02:00:00"]
        main(argv)

        with _open_store(out) as ds:
            assert ds["input"].shape == (1, 192, 16, 16)
            assert ds["target"].shape == (1, 64, 16, 16)
            assert np.isfinite(ds["input"][:]).all()
            assert np.isfinite(ds["target"][:]).all()
            assert ds.attrs["channel_mode"] == "rgb_opaque"
            assert ds.attrs["input_channel_layout"] == [
                "tas[0:64]", "orog[64:128]", "sftlf[128:192]"]

    def test_running_stats_oracle_100_samples(self, synth_tree, monkeypatch,
                                              tmp_path):
        """The acceptance oracle at full cluster fidelity: 100 training
        samples through the real ray mechanics (actor creation,
        working_dir upload, result transport - the fake-ray layer cannot
        catch a transport artefact, e.g. a dtype or contiguity change
        between worker and driver), then the two stats state dicts must
        equal the pooled per-channel numpy mean/std of the stored
        latents to 1e-6 relative, and a resume that extends the build
        must extend the stats over the whole store.

        Defect risk: 100 samples give the numerical-closeness check
        statistical teeth - any systematic bias (the template's EMA
        momentum, an averaged-per-batch variance, a double-counted
        sample) is far larger than the 1e-6 tolerance at this N; a
        handful of samples would leave small biases undetected."""
        apply_synth_env(monkeypatch, synth_tree)
        monkeypatch.setenv("TDB_USE_TINY_VAE", "1")

        out = tmp_path / "out-stats"
        argv = _argv(out, total=60, seed=5) + ["--max-workers", "4"]
        main(argv)
        with _open_store(out) as ds:
            assert ds["input"].shape[0] == 60
            assert np.isfinite(ds["input"][:]).all()
        _assert_store_stats_match_oracle(out, rtol=1e-6, atol=1e-6)

        # extend to 100 on the same root: the stats must now describe
        # all 100 rows (the resume contract, not just the 40 new ones)
        main(_argv(out, total=100, seed=5) + ["--max-workers", "4"])
        with _open_store(out) as ds:
            assert ds["input"].shape[0] == 100
            assert np.isfinite(ds["input"][:]).all()
        _assert_store_stats_match_oracle(out, rtol=1e-6, atol=1e-6)
