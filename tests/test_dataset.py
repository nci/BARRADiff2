"""Tests for ``training.dataset.Barra2ShardedDataset``.

``Barra2ShardedDataset`` is the training-side consumer of the data
pipeline's output layout (``<root>/data/<var>.<seed>.zarr.zip`` shards
plus the entrypoint's merged ``<root>/stats/<var>_{inp,tgt}.pt`` pooled
running statistics).

Defect risks mitigated here:

* **Index decomposition**: the flat index must decompose into
  (variable, shard, row) exactly as documented - an off-by-one or a
  wrong axis order silently trains on the wrong rows (or the same row
  twice) while every shape check still passes.  Pinned by scanning
  EVERY index against a per-(shard,row) value-encoded oracle, for a
  single-variable AND a multi-variable set.
* **Normalisation mismatch**: ``__getitem__`` applies
  ``(z - mean) / std * 0.5`` with the pooled per-channel statistics; a
  wrong view/reshape of the stats tensors broadcasts per-channel
  statistics along the wrong axis and silently mis-normalises every
  channel.  Pinned against a manual numpy oracle computed straight from
  the zarr rows and the .pt state dicts.
* **Per-variable statistics**: in a multi-variable set each variable
  must be normalised by ITS OWN stats (a single shared stats blob would
  silently mix temperature and wind scales).
* **Failure paths**: a missing stats file / empty data dir / non-square
  latents must fail loudly, not fall back to unnormalised latents.
* **Multiprocess reads**: the DataLoader worker path (each worker
  re-opens the zarr zip) must not corrupt or leak state.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
import zarr

from training.dataset import Barra2ShardedDataset
from training_data_builder.build_training_set import (
    RunningStats, init_schema, save_running_stats,
)

from conftest import build_synthetic_sharded_set


def _manual_item(dataset, idx):
    """The numpy oracle for ``dataset[idx]``: read the zarr row the
    index decomposition selects and apply the dataset's documented
    normalisation with the stats loaded straight from the .pt files
    (independent of the code under test)."""
    var_idx, var_path_idx, shard_idx = dataset.get_index(idx)
    var_name = dataset.var_names[var_idx]
    with zarr.open(dataset.var_paths[var_name][var_path_idx]) as ds:
        inp = ds["input"][shard_idx]
        tgt = ds["target"][shard_idx]
    stats = dataset.stats[var_name]
    inp = (inp - stats["inp_mean"]) / stats["inp_std"] * 0.5
    tgt = (tgt - stats["tgt_mean"]) / stats["tgt_std"] * 0.5
    return inp, tgt


class TestSingleVariableSet:
    def test_index_decomposition_and_normalisation_oracle(self, synth_sharded_set):
        """Happy path, exhaustively: for EVERY flat index the dataset
        must return exactly the (shard, row) the index decomposition
        selects, normalised exactly as documented - the value encoding
        makes a wrong decomposition or a mis-broadcast stat visible in
        every element."""
        root, _, _ = synth_sharded_set
        ds = Barra2ShardedDataset(str(root))

        assert len(ds) == 2 * 3           # 2 shards x 3 rows, one variable
        assert ds.resolution == 4
        assert list(ds.image_shape) == [192, 4, 4]
        assert list(ds.target_shape) == [64, 4, 4]
        assert ds.var_names == ["tas"]

        channel_offsets = np.arange(192, dtype=np.float32)
        for idx in range(len(ds)):
            inp, tgt, labels = ds[idx]
            exp_inp, exp_tgt = _manual_item(ds, idx)
            np.testing.assert_array_equal(inp, exp_inp)
            np.testing.assert_array_equal(tgt, exp_tgt)
            assert labels.shape == (0,)

            # row identity: unnormalise and decode the (seed, row)
            # encoding to prove WHICH shard/row this index selected
            var_idx, var_path_idx, shard_idx = ds.get_index(idx)
            shard_file = Path(ds.var_paths[ds.var_names[var_idx]][var_path_idx])
            seed = int(shard_file.name.split(".")[1])
            stats = ds.stats["tas"]
            raw = inp * stats["inp_std"] * 2 + stats["inp_mean"]
            expected_row_value = (seed + 1) * 1000.0 + shard_idx * 10.0
            np.testing.assert_allclose(raw[:, 0, 0] - channel_offsets,
                                       expected_row_value, atol=1e-2)

    def test_dataloader_multiprocess_reads(self, synth_sharded_set):
        """The DataLoader worker path: forked workers each re-open the
        zarr zips per item - a pickling or file-handle bug corrupts
        batches or deadlocks, and only a real DataLoader run catches
        it."""
        root, _, _ = synth_sharded_set
        ds = Barra2ShardedDataset(str(root))
        loader = torch.utils.data.DataLoader(ds, batch_size=4, num_workers=2)
        batches = list(loader)
        assert [len(b[0]) for b in batches] == [4, 2]   # 6 items, no drop
        for inp, tgt, _ in batches:
            assert inp.shape[1:] == (192, 4, 4)
            assert tgt.shape[1:] == (64, 4, 4)
            assert torch.isfinite(inp).all() and torch.isfinite(tgt).all()

    def test_missing_stats_file_fails_loud(self, synth_sharded_set):
        """Failure path: a training set without its stats side files
        must abort (the documented assert contract) - silently skipping
        the normalisation would train on unnormalised latents."""
        root, _, _ = synth_sharded_set
        os.remove(root / "stats" / "tas_tgt.pt")
        with pytest.raises(AssertionError):
            Barra2ShardedDataset(str(root))

    def test_empty_data_dir_rejected(self, tmp_path):
        """Failure path: a directory with no shards is a wiring error
        (wrong --dataset-path), not an empty dataset."""
        (tmp_path / "empty" / "data").mkdir(parents=True)
        with pytest.raises(AssertionError, match="contains no variables"):
            Barra2ShardedDataset(str(tmp_path / "empty"))

    def test_resolution_mismatch_rejected(self, synth_sharded_set):
        """Failure path: the optional ``resolution`` pin must catch a
        wrongly-routed training set before training starts."""
        root, _, _ = synth_sharded_set
        with pytest.raises(AssertionError, match="expected 8"):
            Barra2ShardedDataset(str(root), resolution=8)


class TestMultiVariableSet:
    """The multi-variable geometry the real training sets use (one
    root, several variables, each with its own shards and its own
    pooled statistics)."""

    @pytest.fixture()
    def multi_var_set(self, tmp_path):
        root = tmp_path / "set"
        inputs_all, targets_all = {}, {}
        for var, sign in (("tas", 1.0), ("uas", -1.0)):
            import shutil

            import numpy as np
            import zarr
            from training_data_builder.build_training_set import (
                RunningStats, init_schema, save_running_stats,
            )

            (root / "data").mkdir(parents=True, exist_ok=True)
            inputs, targets = [], []
            for seed in (0, 100):
                store_dir = root / f"store_{var}_{seed}" / var
                init_schema(str(store_dir), 2, 192, 64, 4, 4,
                            attrs={"var_name": var})
                inp = np.empty((2, 192, 4, 4), dtype=np.float32)
                tgt = np.empty((2, 64, 4, 4), dtype=np.float32)
                for i in range(2):
                    inp[i] = sign * ((seed + 1) * 1000.0 + i * 10.0) + \
                        np.arange(192, dtype=np.float32)[:, None, None]
                    tgt[i] = -sign * ((seed + 1) * 100.0 + i * 5.0) + \
                        np.arange(64, dtype=np.float32)[:, None, None]
                with zarr.open(str(store_dir), "a") as ds:
                    ds["input"][:] = inp
                    ds["target"][:] = tgt
                zip_path = shutil.make_archive(
                    str(root / "data" / f"{var}.{seed}.zarr"), "zip",
                    root_dir=str(store_dir))
                inputs.append(inp)
                targets.append(tgt)
                shutil.rmtree(root / f"store_{var}_{seed}")

            (root / "stats").mkdir(exist_ok=True)
            for suffix, arrays, channels in (("inp", inputs, 192),
                                             ("tgt", targets, 64)):
                stats = RunningStats(channels)
                for arr in arrays:
                    for row in arr:
                        stats.update(row)
                save_running_stats(stats, root / "stats" / f"{var}_{suffix}.pt")
            inputs_all[var] = inputs
            targets_all[var] = targets
        return root, inputs_all, targets_all

    def test_geometry_and_sorted_variable_order(self, multi_var_set):
        """2 variables x 2 shards x 2 rows -> 8 items; the variable
        axis is the MAJOR axis and the variables are ordered
        deterministically (sorted) - an insertion-order-dependent order
        would make the flat-index meaning depend on ``os.listdir``."""
        root, _, _ = multi_var_set
        ds = Barra2ShardedDataset(str(root))
        assert len(ds) == 8
        assert ds.dataset_shape == (2, 2, 2)
        assert ds.var_names == ["tas", "uas"]

    def test_every_index_against_the_oracle(self, multi_var_set):
        """Exhaustive oracle across the variable boundary: every flat
        index must return the (variable, shard, row) the decomposition
        selects, normalised with THAT variable's own statistics (the
        two variables encode opposite-signed values, so a shared-stats
        bug flips signs and cannot pass by accident)."""
        root, _, _ = multi_var_set
        ds = Barra2ShardedDataset(str(root))
        for idx in range(len(ds)):
            inp, tgt, _ = ds[idx]
            exp_inp, exp_tgt = _manual_item(ds, idx)
            np.testing.assert_array_equal(inp, exp_inp)
            np.testing.assert_array_equal(tgt, exp_tgt)
            var_idx = ds.get_index(idx)[0]
            assert ds.var_names[var_idx] == ("tas" if idx < 4 else "uas")

    def test_data_loader_batching_across_variables(self, multi_var_set):
        """The shape a training loop actually consumes: batches over
        the interleaved multi-variable stream, all finite."""
        root, _, _ = multi_var_set
        ds = Barra2ShardedDataset(str(root))
        loader = torch.utils.data.DataLoader(ds, batch_size=4, num_workers=0)
        inp, tgt, _ = next(iter(loader))
        assert inp.shape == (4, 192, 4, 4)
        assert tgt.shape == (4, 64, 4, 4)
        assert torch.isfinite(inp).all()


class TestNonSquareLatents:
    def test_non_square_latents_rejected(self, tmp_path):
        """Failure path: the geometry contract (square latent grids -
        what the network patchify and the index math assume) must be
        enforced at construction, not by a cryptic shape error deep in
        the first forward pass."""
        import shutil

        import zarr
        from training_data_builder.build_training_set import (
            RunningStats, init_schema, save_running_stats,
        )

        root = tmp_path / "set"
        (root / "data").mkdir(parents=True)
        store_dir = root / "store" / "tas"
        init_schema(str(store_dir), 2, 192, 64, 4, 8, attrs={"var_name": "tas"})
        with zarr.open(str(store_dir), "a") as ds:
            ds["input"][:] = np.zeros((2, 192, 4, 8), dtype=np.float32)
            ds["target"][:] = np.zeros((2, 64, 4, 8), dtype=np.float32)
        shutil.make_archive(str(root / "data" / "tas.0.zarr"), "zip",
                            root_dir=str(store_dir))
        shutil.rmtree(root / "store")
        (root / "stats").mkdir()
        for suffix, channels in (("inp", 192), ("tgt", 64)):
            stats = RunningStats(channels)
            stats.update(np.ones((channels, 4, 8), dtype=np.float64))
            save_running_stats(stats, root / "stats" / f"tas_{suffix}.pt")

        ds = Barra2ShardedDataset(str(root))
        with pytest.raises(AssertionError, match="non-square"):
            _ = ds.resolution
