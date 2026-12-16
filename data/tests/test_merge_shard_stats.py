"""Tests for training_data_builder.merge_shard_stats (the shard merger).

The sharded entrypoint keeps one running-stats pair per seed
(``<tmp>/stats_<seed>/<var>_{inp,tgt}.pt``) and, once every shard has
landed in ``<output_root>/data/``, merges them into a single pooled
state installed as ``<output_root>/stats/<var>_{inp,tgt}.pt``.
Downstream training normalises the latents with THESE numbers, so the
merged files carry the same correctness weight as the latents
themselves: a wrong merge silently mis-scales every training step -
there is no visible failure anywhere, the model just trains worse.

Defect risks mitigated here:

* **wrong pooling math**: mean-of-shard-means / averaged shard
  variances are the template's BatchNorm defects (README §4.9)
  reincarnated at shard level; only the exact pooled numpy oracle
  (1e-12) accepts a correct merge, and only shards with visibly
  different statistics and sizes make the wrong forms measurably
  different from the truth.
* **silently dropped shards**: a missing directory, a missing side
  file, a torn file, a 0-sample state or a side-count disagreement
  must each ABORT the run - every one would otherwise shrink the
  statistics while ``data/`` still contains the shard's rows (the
  stats would describe less data than the training set holds, with
  nothing else in the pipeline noticing).
* **half-updated output**: a failing merge must leave the previous
  stats files untouched (every shard is loaded and validated before
  the first write) and the successful writes must be atomic (torn
  ``.pt`` files would brick the next consumer).
* **side mix-ups**: input and target stats are NOT interchangeable
  (192 vs 64 channels in production); each side is merged separately
  and cross-shard channel disagreements fail loud.
* **CLI plumbing**: the entrypoint parses the merger's stdout as the
  run's summary, so the totals it prints must be the merged totals;
  usage errors must exit 2 (argparse) naming the offending value.
"""

from __future__ import annotations

import os
import shutil

import numpy as np
import pytest
import torch
import zarr

from helpers import apply_synth_env, pooled_channel_moments
from training_data_builder import merge_shard_stats as mss
from training_data_builder.build_training_set import (
    RunningStats, save_running_stats,
)


# ---------------------------------------------------------------------------
# Helpers: build per-shard stats exactly like a builder run leaves them
# ---------------------------------------------------------------------------


def _shard_samples(seed, n, offset=0.0, channels=6, h=4, w=4):
    """Latent-like samples of one *shard*: drifting per-sample means
    (so the between-sample variance is non-trivial), a per-seed rng and
    a per-shard offset, so different shards have visibly different
    pooled statistics - a merge that averaged shard means must fail the
    oracle rather than pass by coincidence."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        base = (100.0 + 37.0 * i + offset) * np.ones((channels, 1, 1),
                                                     np.float32)
        scale = (0.5 + 2.0 * np.arange(channels))[:, None, None]
        out.append((base + scale * rng.standard_normal(
            (channels, h, w))).astype(np.float32))
    return out


def _write_shard_dir(root, name, var, inp_samples, tgt_samples):
    """Write one shard's stats dir exactly like a completed builder run:
    pooled stats of exactly its samples, as the two side files the
    merger consumes."""
    stats_dir = os.path.join(str(root), name)
    os.makedirs(stats_dir)
    for suffix, samples in (("inp", inp_samples), ("tgt", tgt_samples)):
        stats = RunningStats(samples[0].shape[0])
        for x in samples:
            stats.update(x)
        save_running_stats(stats,
                           os.path.join(stats_dir, f"{var}_{suffix}.pt"))
    return stats_dir


def _assert_stats_file_matches_oracle(path, arrays, rtol=1e-12, atol=1e-12):
    """Assert the state dict at ``path`` equals the pooled per-channel
    numpy oracle over ``arrays`` (a list of (N, C, h, w) arrays, one per
    shard) and tracks exactly their rows."""
    union = np.concatenate([np.asarray(a) for a in arrays], axis=0)
    mean, var = pooled_channel_moments(union)
    sd = torch.load(path, weights_only=True)
    np.testing.assert_allclose(sd["running_mean"].numpy(), mean,
                               rtol=rtol, atol=atol)
    np.testing.assert_allclose(sd["running_var"].numpy(), var,
                               rtol=rtol, atol=atol)
    assert sd["running_mean"].shape == (union.shape[1],)
    assert int(sd["num_batches_tracked"]) == union.shape[0]
    assert int(sd["num_values_tracked"]) == \
        union.shape[0] * union.shape[2] * union.shape[3]


# ---------------------------------------------------------------------------
# The merger: happy and boundary paths
# ---------------------------------------------------------------------------


class TestMergeShardStatsHappy:
    def test_two_shards_merge_to_pooled_oracle(self, tmp_path):
        """Happy path, the entrypoint's actual shape: two shards with
        different sizes, different channel counts per side (8 input /
        4 target, standing in for 192/64) and visibly different
        statistics merge to EXACTLY the pooled per-channel mean /
        unbiased variance of the union of their samples - the merged
        file is the dataset-wide contract downstream normalisation
        consumes, and mean-of-means / averaged variances must fail
        it."""
        var = "tas"
        a_inp = _shard_samples(seed=3, n=2, channels=8)
        a_tgt = _shard_samples(seed=4, n=2, channels=4)
        b_inp = _shard_samples(seed=5, n=3, channels=8, offset=500.0)
        b_tgt = _shard_samples(seed=6, n=3, channels=4, offset=-200.0)
        dir_a = _write_shard_dir(tmp_path, "stats_0", var, a_inp, a_tgt)
        dir_b = _write_shard_dir(tmp_path, "stats_100", var, b_inp, b_tgt)
        out_dir = tmp_path / "out" / "stats"      # absent: must be created

        rc = mss.main(["--var-name", var,
                       "--shard-stats-dirs", dir_a, dir_b,
                       "--output-dir", str(out_dir)])
        assert rc == 0
        _assert_stats_file_matches_oracle(out_dir / f"{var}_inp.pt",
                                          [np.stack(a_inp + b_inp)])
        _assert_stats_file_matches_oracle(out_dir / f"{var}_tgt.pt",
                                          [np.stack(a_tgt + b_tgt)])
        # exactly the two merged files, no atomic-save tmp leftovers
        assert sorted(os.listdir(out_dir)) == [f"{var}_inp.pt",
                                               f"{var}_tgt.pt"]

    def test_merge_returns_the_pooled_accumulators(self, tmp_path):
        """API contract: merge_shard_stats() returns the merged
        accumulators it persisted, so callers (tests, tooling) can
        inspect them without re-loading - and a returned accumulator
        that disagreed with the file would mean the write path dropped
        something."""
        var = "tas"
        samples = _shard_samples(seed=1, n=3)
        shard = _write_shard_dir(tmp_path, "stats_0", var, samples,
                                 _shard_samples(seed=2, n=3, channels=3))
        out_dir = tmp_path / "stats"
        inp, tgt = mss.merge_shard_stats(var, [shard], str(out_dir))
        assert int(inp.num_batches_tracked.item()) == 3
        assert int(tgt.num_batches_tracked.item()) == 3
        saved = torch.load(out_dir / f"{var}_inp.pt", weights_only=True)
        torch.testing.assert_close(inp.running_mean,
                                   saved["running_mean"], rtol=0, atol=0)

    def test_single_shard_merge_is_identity(self, tmp_path):
        """Boundary path: a --seed-list of one seed must merge to a
        state equal to that shard's own statistics (merge with an
        empty accumulator is the identity), not to zeroed or
        re-scaled stats - the single-shard build is a legitimate
        entrypoint invocation and its stats must survive unchanged."""
        var = "tas"
        inp_samples = _shard_samples(seed=42, n=3)
        tgt_samples = _shard_samples(seed=43, n=3, channels=5)
        shard = _write_shard_dir(tmp_path, "stats_7", var, inp_samples,
                                 tgt_samples)
        out_dir = tmp_path / "stats"
        assert mss.main(["--var-name", var,
                         "--shard-stats-dirs", shard,
                         "--output-dir", str(out_dir)]) == 0
        _assert_stats_file_matches_oracle(out_dir / f"{var}_inp.pt",
                                          [np.stack(inp_samples)])
        _assert_stats_file_matches_oracle(out_dir / f"{var}_tgt.pt",
                                          [np.stack(tgt_samples)])

    def test_merge_is_independent_of_shard_dir_order(self, tmp_path):
        """Boundary path: the entrypoint passes the dirs in --seed-list
        order; the pooled result must not depend on that arbitrary
        choice (the merge identity is commutative up to float64
        rounding), or re-running a build with reordered seeds would
        silently change the dataset statistics."""
        var = "tas"
        shards, unions = [], {"inp": [], "tgt": []}
        for seed, n, off in ((0, 2, 0.0), (100, 3, 300.0), (7, 4, 90.0)):
            inp = _shard_samples(seed=seed, n=n, offset=off)
            tgt = _shard_samples(seed=seed + 1, n=n, offset=-off,
                                 channels=4)
            shards.append(_write_shard_dir(tmp_path, f"stats_{seed}", var,
                                           inp, tgt))
            unions["inp"].append(np.stack(inp))
            unions["tgt"].append(np.stack(tgt))
        out_forward, out_reverse = tmp_path / "fwd", tmp_path / "rev"
        mss.main(["--var-name", var, "--shard-stats-dirs", *shards,
                  "--output-dir", str(out_forward)])
        mss.main(["--var-name", var, "--shard-stats-dirs",
                  *reversed(shards), "--output-dir", str(out_reverse)])
        for suffix in ("inp", "tgt"):
            a = torch.load(out_forward / f"{var}_{suffix}.pt",
                           weights_only=True)
            b = torch.load(out_reverse / f"{var}_{suffix}.pt",
                           weights_only=True)
            torch.testing.assert_close(a["running_mean"], b["running_mean"],
                                       rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(a["running_var"], b["running_var"],
                                       rtol=1e-12, atol=1e-12)
            _assert_stats_file_matches_oracle(out_forward / f"{var}_{suffix}.pt",
                                              unions[suffix])

    def test_stale_output_files_are_replaced(self, tmp_path):
        """The 'replace' contract: files already present in the output
        dir belong to a PREVIOUS run and must be replaced wholesale by
        the merged state - a merge that folded the stale file in (or
        appended to it) would double-count a dead dataset, and one that
        refused to overwrite would leave stale statistics describing
        data that no longer exists."""
        var = "tas"
        samples = _shard_samples(seed=9, n=2)
        shard = _write_shard_dir(tmp_path, "stats_0", var, samples,
                                 _shard_samples(seed=10, n=2, channels=3))
        out_dir = tmp_path / "stats"
        out_dir.mkdir()
        (out_dir / f"{var}_inp.pt").write_bytes(
            b"stale garbage from a previous run")
        (out_dir / f"{var}_tgt.pt").write_bytes(b"same")
        assert mss.main(["--var-name", var,
                         "--shard-stats-dirs", shard,
                         "--output-dir", str(out_dir)]) == 0
        _assert_stats_file_matches_oracle(out_dir / f"{var}_inp.pt",
                                          [np.stack(samples)])

    def test_summary_line_names_the_merged_totals(self, tmp_path, capsys):
        """The entrypoint's stdout is the operator's record of the run:
        the summary must name the variable, the pooled sample count and
        the output dir (a summary printing per-shard or zero counts
        would hide exactly the under-description this tool exists to
        prevent)."""
        var = "tas"
        samples = _shard_samples(seed=1, n=2)
        shard = _write_shard_dir(tmp_path, "stats_0", var, samples,
                                 _shard_samples(seed=2, n=2, channels=3))
        out_dir = tmp_path / "stats"
        mss.main(["--var-name", var, "--shard-stats-dirs", shard,
                  "--output-dir", str(out_dir)])
        out = capsys.readouterr().out
        assert "merged running stats for 'tas'" in out
        assert "1 shard(s), 2 samples" in out
        assert str(out_dir) in out


# ---------------------------------------------------------------------------
# The merger: failure paths (fail loud, never silently shrink the stats)
# ---------------------------------------------------------------------------


class TestMergeShardStatsFailures:
    def _good_shard(self, tmp_path, var="tas"):
        samples = _shard_samples(seed=1, n=2)
        return _write_shard_dir(tmp_path, "stats_0", var, samples,
                                _shard_samples(seed=2, n=2, channels=3))

    def _run(self, dirs, out_dir, var="tas"):
        return mss.main(["--var-name", var,
                         "--shard-stats-dirs", *dirs,
                         "--output-dir", str(out_dir)])

    @staticmethod
    def _plant_previous_good_stats(out_dir, var="tas"):
        """A previous run's merged stats that a failing merge must leave
        untouched (returns the planted bytes for comparison)."""
        out_dir.mkdir(parents=True)
        planted = {}
        for suffix, channels in (("inp", 6), ("tgt", 3)):
            stats = RunningStats(channels)
            stats.update(_shard_samples(seed=77, n=1,
                                        channels=channels)[0])
            save_running_stats(
                stats, os.path.join(out_dir, f"{var}_{suffix}.pt"))
            planted[suffix] = (out_dir / f"{var}_{suffix}.pt").read_bytes()
        return planted

    def test_missing_shard_dir_aborts_untouched_output(self, tmp_path):
        """Failure path: a shard stats directory that does not exist
        means the shard set is incomplete (a lost shard, a wrong
        --seed-list); merging the rest would install statistics that
        describe less data than data/ contains.  Must abort, and must
        leave a previous run's installed stats untouched."""
        good = self._good_shard(tmp_path)
        out_dir = tmp_path / "stats"
        planted = self._plant_previous_good_stats(out_dir)
        with pytest.raises(FileNotFoundError, match="does not exist"):
            self._run([good, str(tmp_path / "stats_missing")], out_dir)
        for suffix, blob in planted.items():
            assert (out_dir / f"tas_{suffix}.pt").read_bytes() == blob

    def test_missing_side_file_aborts(self, tmp_path):
        """Failure path: a shard dir holding only one of the two side
        files (a crash between the builder's two saves, or a partial
        copy) must abort - the missing side would silently drop that
        shard's input or target statistics."""
        shard = self._good_shard(tmp_path)
        os.remove(os.path.join(shard, "tas_tgt.pt"))
        out_dir = tmp_path / "stats"
        with pytest.raises(FileNotFoundError, match="tas_tgt.pt"):
            self._run([shard], out_dir)
        assert not out_dir.exists()          # nothing written at all

    def test_torn_stats_file_aborts(self, tmp_path):
        """Failure path: a torn .pt file (crash mid-save) is unreadable;
        the driver's resume path heals this by replaying its zarr store,
        but the merger has no store - silently substituting an empty
        accumulator would shrink the stats.  Must abort naming the
        file."""
        shard = self._good_shard(tmp_path)
        with open(os.path.join(shard, "tas_inp.pt"), "wb") as fh:
            fh.write(b"not a torch archive: torn by a crash")
        with pytest.raises(RuntimeError, match="unreadable"):
            self._run([shard], tmp_path / "stats")

    def test_zero_sample_shard_aborts(self, tmp_path):
        """Failure path: a loadable state dict that tracked 0 samples
        describes NO data - the entrypoint requires a positive
        --num-samples-per-shard, so this is a torn/lost file in
        disguise.  Merging it in is mathematically a no-op but would
        certify a shard whose statistics are gone."""
        var = "tas"
        empty_dir = os.path.join(tmp_path, "stats_0")
        os.makedirs(empty_dir)
        for suffix, channels in (("inp", 6), ("tgt", 3)):
            save_running_stats(RunningStats(channels),
                               os.path.join(empty_dir,
                                            f"{var}_{suffix}.pt"))
        with pytest.raises(RuntimeError, match="0 samples"):
            self._run([empty_dir], tmp_path / "stats")

    def test_side_sample_count_disagreement_aborts(self, tmp_path):
        """Failure path: one shard's input stats tracking a different
        sample count than its target stats means one side is stale or
        corrupt (a completed shard folds both sides after every row);
        merging would pair statistics that describe different data."""
        var = "tas"
        stats_dir = os.path.join(tmp_path, "stats_0")
        os.makedirs(stats_dir)
        inp_samples = _shard_samples(seed=1, n=2)
        for suffix, samples in (("inp", inp_samples),
                                ("tgt", _shard_samples(seed=2, n=3,
                                                       channels=3))):
            stats = RunningStats(samples[0].shape[0])
            for x in samples:
                stats.update(x)
            save_running_stats(stats,
                               os.path.join(stats_dir, f"{var}_{suffix}.pt"))
        with pytest.raises(RuntimeError, match="disagree on the sample"):
            self._run([stats_dir], tmp_path / "stats")

    def test_channel_mismatch_across_shards_aborts(self, tmp_path):
        """Failure path: shards whose input stats carry different
        channel counts (a wrong-var or wrong-side file in one shard
        dir) must abort at the merge - broadcasting them would
        misalign every channel's pooled statistic."""
        var = "tas"
        good = self._good_shard(tmp_path)
        other = _write_shard_dir(tmp_path, "stats_100", var,
                                 _shard_samples(seed=5, n=2, channels=5),
                                 _shard_samples(seed=6, n=2, channels=3))
        with pytest.raises(ValueError, match="channels"):
            self._run([good, other], tmp_path / "stats")

    def test_foreign_state_dict_aborts(self, tmp_path):
        """Failure path: a pickle that is not a RunningStats state dict
        (another tool's file, a format drift) must abort rather than
        half-load or crash with an unrelated error."""
        shard = self._good_shard(tmp_path)
        torch.save({"unexpected": torch.zeros(3, dtype=torch.float64)},
                   os.path.join(shard, "tas_inp.pt"))
        with pytest.raises(RuntimeError, match="not a RunningStats"):
            self._run([shard], tmp_path / "stats")

    def test_validation_happens_before_any_write(self, tmp_path):
        """Failure path for the write ordering: with shard 1 valid and
        shard 2 broken, nothing may be written - a merger that saved
        each side (or each shard) as it went would leave a half-merged
        state behind, and the next consumer could not tell it from a
        complete one."""
        good = self._good_shard(tmp_path)
        broken = os.path.join(tmp_path, "stats_broken")
        os.makedirs(broken)
        for suffix, channels in (("inp", 6), ("tgt", 3)):
            save_running_stats(RunningStats(channels),
                               os.path.join(broken, f"tas_{suffix}.pt"))
        out_dir = tmp_path / "stats"
        planted = self._plant_previous_good_stats(out_dir)
        with pytest.raises(RuntimeError):
            self._run([good, broken], out_dir)
        for suffix, blob in planted.items():
            assert (out_dir / f"tas_{suffix}.pt").read_bytes() == blob


# ---------------------------------------------------------------------------
# CLI contract (argparse)
# ---------------------------------------------------------------------------


class TestMergeCliContract:
    def test_bad_var_name_is_a_usage_error(self, capsys):
        """The var name becomes the stats FILENAME; path-hostile values
        must be rejected at parse time with exit 2 (argparse semantics,
        matching the entrypoint's own --var-name validation) - not
        crash later inside a file operation."""
        with pytest.raises(SystemExit) as ei:
            mss.main(["--var-name", "ta s", "--shard-stats-dirs", "d",
                      "--output-dir", "o"])
        assert ei.value.code == 2
        assert "must be a BARRA2 variable name" in capsys.readouterr().err

    def test_missing_required_options_are_usage_errors(self):
        """Each of the three options is required: a merge invoked
        without them must be a usage error (exit 2), not a TypeError
        deep inside the merger."""
        argvs = [[],
                 ["--var-name", "tas"],
                 ["--var-name", "tas", "--shard-stats-dirs", "d"],
                 ["--shard-stats-dirs", "d", "--output-dir", "o"]]
        for argv in argvs:
            with pytest.raises(SystemExit) as ei:
                mss.main(argv)
            assert ei.value.code == 2

    def test_empty_shard_dir_list_is_a_usage_error(self, capsys):
        """`--shard-stats-dirs` with no values must be a usage error:
        the entrypoint always passes >= 1 dir (it validates >= 1 seed),
        and an empty list reaching merge_shard_stats() would need its
        own guard - argparse rejecting it keeps one code path."""
        with pytest.raises(SystemExit) as ei:
            mss.main(["--var-name", "tas", "--shard-stats-dirs",
                      "--output-dir", "o"])
        assert ei.value.code == 2
        assert "--shard-stats-dirs" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Real-builder integration (marked: boots actual local ray clusters)
# ---------------------------------------------------------------------------


@pytest.mark.ray
class TestRealBuilderShardsMerge:
    def test_two_real_shards_merge_matches_oracle(self, synth_tree,
                                                  monkeypatch, tmp_path):
        """Integration at full cluster fidelity: two REAL builder runs
        (different sampler seeds, tiny VAE, synthetic analytic tree),
        each followed by the entrypoint's exact per-shard bookkeeping
        (move data/stats aside, drop the task checkpoint), then the
        REAL merge CLI pools the per-shard stats files.  The installed
        state dicts must equal the pooled per-channel numpy mean /
        unbiased variance over BOTH stores' rows, with one tracked
        sample per stored row.

        Defect risk: the unit layers above stub or fake the builder;
        only this test catches a transport/plumbing artefact between
        the real builder's stats files and the real merger - e.g. a
        dtype/shape drift in what build_training_set persists, a path
        layout mismatch with the entrypoint's stats_<seed> moves, or
        seed-order interference between the two shard builds."""
        apply_synth_env(monkeypatch, synth_tree)
        monkeypatch.setenv("TDB_USE_TINY_VAE", "1")
        from training_data_builder import build_training_set as bts

        tmp_root = tmp_path / "tmp_build"
        out_stats = tmp_path / "out" / "stats"
        store_paths = []
        for seed in (0, 100):
            bts.main(["--var", "tas", "--total-samples", "3",
                      "--output-root", str(tmp_root),
                      "--seed", str(seed), "--patch-size", "64",
                      "--start-time", "2022-01-01T00:00:00",
                      "--end-time", "2022-01-01T02:00:00",
                      "--shape-probe-time", "2022-01-01T01:00:00",
                      "--max-workers", "2"])
            # mirror the entrypoint's per-shard bookkeeping EXACTLY
            # (data_<seed>/stats_<seed> moves + dropping the task
            # checkpoint), or the second build would resume the first
            shutil.move(str(tmp_root / "data"),
                        str(tmp_root / f"data_{seed}"))
            shutil.move(str(tmp_root / "stats"),
                        str(tmp_root / f"stats_{seed}"))
            shutil.rmtree(str(tmp_root / "tasks"))
            store_paths.append(str(tmp_root / f"data_{seed}" / "tas"))

        assert mss.main(["--var-name", "tas",
                         "--shard-stats-dirs",
                         str(tmp_root / "stats_0"),
                         str(tmp_root / "stats_100"),
                         "--output-dir", str(out_stats)]) == 0

        inputs = np.concatenate(
            [np.asarray(zarr.open(p, "r")["input"][:]) for p in store_paths])
        targets = np.concatenate(
            [np.asarray(zarr.open(p, "r")["target"][:]) for p in store_paths])
        # the two seeds sampled different (time, crop) sets: the union
        # oracle is a real pool, not two copies of one shard
        assert not np.array_equal(
            zarr.open(store_paths[0], "r")["input"][0],
            zarr.open(store_paths[1], "r")["input"][0])
        for suffix, arr in (("inp", inputs), ("tgt", targets)):
            _assert_stats_file_matches_oracle(out_stats / f"tas_{suffix}.pt",
                                              [arr], rtol=1e-9, atol=1e-9)
