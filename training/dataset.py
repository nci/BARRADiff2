"""The sharded latent training set reader.

``Barra2ShardedDataset`` consumes the output layout of the training-set
builder (``data/scripts/run_build_sharded_training_set.sh``):

* shards: ``<path>/data/<var_name>.<seed>.zarr.zip`` - zarr groups with
  an ``input`` array (conditioning latents, ``[rows, 192, h, w]``) and a
  ``target`` array (target latents, ``[rows, 64, h, w]``);
* pooled running statistics: ``<path>/stats/<var>_inp.pt`` /
  ``<var>_tgt.pt`` - the per-channel mean / unbiased variance of exactly
  the stored latent rows, merged across every shard by the builder.

Every ``__getitem__`` returns ``(input, target, labels)`` where both
latents are normalised with the training set's pooled per-channel
statistics as ``(z - mean) / std * 0.5`` (mapping the per-channel
distribution to roughly ``[-0.5, 0.5]``), and ``labels`` is an empty
float32 vector (the pipeline is label-free; it exists so the training
loop's batch unpacking stays uniform).

Flat-index layout: the dataset is the Cartesian product
``(variable, shard, row)`` in C order - variable-major, then shard,
then row - so ``len(dataset) == n_vars * n_shards * n_rows`` and the
index decomposition (:meth:`Barra2ShardedDataset.get_index`) is a pure
function of the dataset geometry.
"""

from __future__ import annotations

import os
from itertools import accumulate
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import zarr

__all__ = ["Barra2ShardedDataset"]


class Barra2ShardedDataset(torch.utils.data.Dataset):
    """Multi-variable, multi-shard latent training set.

    Args:
        path: the training-set root (must contain ``data/`` and
            ``stats/`` as produced by the builder).
        resolution: optionally pin the expected latent spatial size
            (height == width). ``None`` accepts any (square) size; a
            mismatch aborts - silently training on a differently-shaped
            set would crash deep inside the network with an opaque
            shape error.

    Defect risks mitigated by the constructor's fail-loud checks:
    * a wrong ``path`` (no shards at all) is a wiring error, not an
      empty dataset;
    * a missing or torn stats file must abort: silently skipping the
      normalisation would feed the network raw-scale latents and
      diverge every loss curve that looked healthy until then.
    """

    def __init__(self, path: str, resolution: Optional[int] = None):
        self.data_path = os.path.join(path, 'data')
        self.var_paths: dict = {}

        files = os.listdir(self.data_path)
        test_var_name = None
        for f in sorted(files):
            var_path = os.path.join(self.data_path, f)
            if f.endswith('.zarr.zip'):
                v_parts = f.split('.')
                v_name = v_parts[0]
                if v_name not in self.var_paths:
                    self.var_paths[v_name] = []

                self.var_paths[v_name].append(var_path)

                if test_var_name is None:
                    test_var_name = v_name

        assert len(self.var_paths) > 0, f'{path} contains no variables'

        with zarr.open(self.var_paths[test_var_name][0]) as ds:
            shard_shape = ds['input'].shape

        total_samples_per_var = shard_shape[0] * len(self.var_paths[test_var_name])
        total_samples = total_samples_per_var * len(self.var_paths)
        raw_shape = (total_samples,) + tuple(shard_shape[1:])

        self.var_names = sorted(self.var_paths.keys())
        # dataset_shape = (n_vars, n_shards, n_rows) - the axes the flat
        # index decomposes into (variable-major, then shard, then row).
        self.dataset_shape = (len(self.var_paths),
                              len(self.var_paths[test_var_name]),
                              shard_shape[0])

        stats = {}
        stats_shape = (-1, 1, 1)
        for v_name in self.var_names:
            inp_stats_path = os.path.join(path, f'stats/{v_name}_inp.pt')
            assert os.path.exists(inp_stats_path), \
                f'missing input stats file: {inp_stats_path}'

            tgt_stats_path = os.path.join(path, f'stats/{v_name}_tgt.pt')
            assert os.path.exists(tgt_stats_path), \
                f'missing target stats file: {tgt_stats_path}'

            inp_state_dict = torch.load(inp_stats_path, weights_only=True)
            tgt_state_dict = torch.load(tgt_stats_path, weights_only=True)
            stats[v_name] = {
                'inp_mean': inp_state_dict['running_mean'].cpu().view(stats_shape).numpy().astype(np.float32),
                'inp_std': inp_state_dict['running_var'].sqrt().cpu().view(stats_shape).numpy().astype(np.float32),
                'tgt_mean': tgt_state_dict['running_mean'].cpu().view(stats_shape).numpy().astype(np.float32),
                'tgt_std': tgt_state_dict['running_var'].sqrt().cpu().view(stats_shape).numpy().astype(np.float32),
            }

        self.stats = stats
        self.raw_shape = raw_shape

        if resolution is not None:
            assert self.resolution == resolution, (
                f'the training set at {path} has {self.resolution}x'
                f'{self.resolution} latents, expected {resolution}')

    # ------------------------------------------------------------------ #
    # geometry
    # ------------------------------------------------------------------ #

    def get_index(self, arr_idx: int) -> Tuple[int, int, int]:
        """Decompose a flat index into (variable, shard, row) coordinates."""
        shape_prod = accumulate(reversed(self.dataset_shape), lambda accum, x: accum * x)
        shape_prod = list(reversed(list(shape_prod)))

        n_dims = len(self.dataset_shape)
        dim_coords = [None, ] * n_dims
        for i_dim in range(n_dims):
            coord = arr_idx % shape_prod[i_dim]
            if i_dim < n_dims - 1:
                coord = coord // shape_prod[i_dim + 1]
            dim_coords[i_dim] = coord

        return tuple(dim_coords)  # type: ignore[return-value]

    def __len__(self) -> int:
        return self.raw_shape[0]

    @property
    def resolution(self) -> int:
        """Latent spatial resolution (latents are square)."""
        h, w = self.raw_shape[-2], self.raw_shape[-1]
        assert h == w, \
            f'non-square latents {h}x{w}: the index/shape contract of ' \
            'this dataset (and the network patchify) assumes square grids'
        return int(h)

    @property
    def image_shape(self) -> Tuple[int, int, int]:
        """The conditioning (input) latent shape ``(channels, h, w)``."""
        return tuple(self.raw_shape[1:])  # type: ignore[return-value]

    @property
    def target_shape(self) -> Tuple[int, int, int]:
        """The target latent shape ``(channels, h, w)``.

        Read from the first shard's ``target`` array: the input rows
        only describe the conditioning geometry, and a set whose two
        sides disagreed must fail here, not inside the network.
        """
        with zarr.open(self.var_paths[self.var_names[0]][0]) as ds:
            shape = tuple(ds['target'].shape[1:])
        return shape  # type: ignore[return-value]

    # ------------------------------------------------------------------ #
    # item access
    # ------------------------------------------------------------------ #

    def __getitem__(self, idx: int):
        coords = self.get_index(idx)

        var_idx, var_path_idx, shard_idx = coords

        v_name = self.var_names[var_idx]
        v_path = self.var_paths[v_name][var_path_idx]

        with zarr.open(v_path) as ds:
            inp = ds['input'][shard_idx]
            tgt = ds['target'][shard_idx]

        inp = (inp - self.stats[v_name]['inp_mean']) / self.stats[v_name]['inp_std'] * 0.5
        tgt = (tgt - self.stats[v_name]['tgt_mean']) / self.stats[v_name]['tgt_std'] * 0.5

        return inp, tgt, np.zeros(0).astype(np.float32)
