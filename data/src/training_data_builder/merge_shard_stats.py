"""Merge the per-shard running statistics of a sharded training-set build.

``scripts/run_build_sharded_training_set.sh`` builds one shard per seed,
each with its own builder run and therefore its own running-stats side
files (the builder persists them after every accepted sample)::

    <tmp_output_root>/stats_<seed>/<var>_inp.pt, <var>_tgt.pt

Once every shard has been zipped, verified and landed in
``<output_root>/data/``, the entrypoint invokes this module ONCE to pool
all per-shard accumulators into a single state that describes exactly
the rows of EVERY shard, and installs it as the training set's running
statistics::

    <output_root>/stats/<var>_inp.pt, <var>_tgt.pt

replacing whatever a previous run left there (the files are derived
state; a stale one must not survive a rebuild).

The pooled merge is exact: :meth:`RunningStats.merge` is the Chan et
al. parallel-merge form of Welford's algorithm in float64, so the
merged buffers equal a two-pass numpy mean / unbiased variance over all
shards' stored latents to ~1e-12 relative - the contract the per-shard
stats promise (README §1.2), extended across shards - and it does not
depend on the order the shard directories are given in.

Fail-loud contract (every clause tested): the merger REFUSES

* a shard stats directory, or either of a shard's two side files, that
  is missing - a lost shard's samples must not silently vanish from
  the dataset statistics;
* a torn / unreadable / foreign ``.pt`` file - the driver's resume
  path can heal such a file by replaying its zarr store, but the
  merger has no store to replay: silently substituting an empty
  accumulator would make the merged stats describe less data than
  ``data/`` contains;
* per-shard stats that describe 0 samples, or whose input and target
  sides disagree on the sample count - every completed shard folds
  both sides after each stored row, so either means a broken shard;
* state dicts whose channel count disagrees across shards (input 192
  vs target 64 must never be interchangeable).

and it writes the merged files only after every shard loaded and
validated, atomically (tmp file + ``os.replace``), so a failing merge
never leaves a half-updated stats directory behind.

Usage::

    python -m training_data_builder.merge_shard_stats \\
        --var-name tas \\
        --shard-stats-dirs <tmp>/stats_0 <tmp>/stats_100 \\
        --output-dir <output_root>/stats
"""

from __future__ import annotations

import argparse
import os
import re
import sys

import torch

from training_data_builder.build_training_set import (
    RunningStats, merge_running_stats, save_running_stats,
)

#: The BARRA2 variable charset (mirrors the entrypoint's --var-name
#: validation): the name becomes part of the stats FILENAME
#: ``<var>_inp.pt`` / ``<var>_tgt.pt``, so path-hostile names must be
#: rejected here too - the merger is independently invokable, not only
#: through the entrypoint that already validates.
_VAR_NAME_RE = re.compile(r"[A-Za-z0-9_]+\Z")


def load_shard_stats(path) -> RunningStats:
    """Load one shard's stats state dict, inferring the channel count.

    Unlike the driver's :func:`load_running_stats` - which knows the
    channel count up front and *heals* a missing/torn file to a fresh
    accumulator (its startup reconciliation then rebuilds from the
    zarr store) - this loader is STRICT: anything it cannot load
    faithfully raises, because the merger has no store to heal from.
    The channel count is inferred from the file itself so the merger
    works for any latent geometry (the entrypoint's shards always
    carry 192 input / 64 target channels, but the contract is
    channel-agnostic and cross-shard consistency is enforced by
    :meth:`RunningStats.merge`).

    Raises
    ------
    FileNotFoundError
        The file is absent: a completed shard writes both side files
        after every accepted sample, so a missing file means that
        shard's statistics were lost and must not be silently skipped.
    RuntimeError
        The file is torn/unreadable (a crash mid-save), is not a
        ``RunningStats`` state dict, or is internally inconsistent -
        ``load_state_dict(strict=True)`` catches wrong shapes and
        missing buffers.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"running stats file {path} does not exist; every completed "
            f"shard writes it after every accepted sample - a missing "
            f"file means the shard's stats were lost and the merge must "
            f"not silently skip them")
    try:
        state = torch.load(path, weights_only=True, map_location="cpu")
    except Exception as exc:
        raise RuntimeError(
            f"running stats file {path} is unreadable ({exc!r}); refusing "
            f"to merge a possibly-torn state - the driver can heal this "
            f"from its zarr store, the merger cannot") from exc
    if not (isinstance(state, dict) and "running_mean" in state
            and isinstance(state["running_mean"], torch.Tensor)
            and state["running_mean"].dim() == 1):
        raise RuntimeError(
            f"running stats file {path} is not a RunningStats state dict")
    stats = RunningStats(int(state["running_mean"].shape[0]))
    stats.load_state_dict(state, strict=True)
    return stats


def merge_shard_stats(var_name, shard_stats_dirs, output_dir):
    """Pool every shard's running stats and install the merged state.

    Loads ``<var_name>_inp.pt`` / ``<var_name>_tgt.pt`` from every
    directory in ``shard_stats_dirs`` (in the given order - the pooled
    result is order-independent to float64 rounding), merges each side
    across shards, and atomically writes the pooled state dicts to
    ``<output_dir>/<var_name>_inp.pt`` / ``<var_name>_tgt.pt``
    (the directory is created if absent; existing files are replaced).

    Nothing is written until every shard has loaded and validated, so
    a failing merge leaves the previous stats untouched (see the module
    docstring for the full fail-loud contract).

    Returns
    -------
    (input_stats, target_stats) : tuple of :class:`RunningStats`
        The merged accumulators that were persisted.
    """
    var_name = str(var_name)
    shard_stats_dirs = [str(d) for d in shard_stats_dirs]
    if not shard_stats_dirs:
        raise ValueError("no shard stats directories given")

    # ---- load and validate EVERY shard before writing anything ------
    inp_list, tgt_list = [], []
    for stats_dir in shard_stats_dirs:
        if not os.path.isdir(stats_dir):
            raise FileNotFoundError(
                f"shard stats directory {stats_dir} does not exist; "
                f"refusing to merge a shard set that lost a shard")
        inp_path = os.path.join(stats_dir, f"{var_name}_inp.pt")
        tgt_path = os.path.join(stats_dir, f"{var_name}_tgt.pt")
        try:
            inp = load_shard_stats(inp_path)
            tgt = load_shard_stats(tgt_path)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            # attribute the failure to the shard even when the message
            # only names the file inside it
            raise type(exc)(f"shard {stats_dir}: {exc}") from exc
        n_inp = int(inp.num_batches_tracked.item())
        n_tgt = int(tgt.num_batches_tracked.item())
        if n_inp == 0 or n_tgt == 0:
            raise RuntimeError(
                f"shard stats in {stats_dir} describe 0 samples; every "
                f"completed shard has at least one (the entrypoint "
                f"requires a positive --num-samples-per-shard), so this "
                f"is a torn or lost file and must fail the merge rather "
                f"than silently shrink the dataset statistics")
        if n_inp != n_tgt:
            raise RuntimeError(
                f"shard stats in {stats_dir} disagree on the sample "
                f"count: input tracked {n_inp}, target {n_tgt}; a "
                f"completed shard folds both sides after every stored "
                f"row, so one side is stale or corrupt")
        inp_list.append(inp)
        tgt_list.append(tgt)

    inp_merged = merge_running_stats(inp_list)
    tgt_merged = merge_running_stats(tgt_list)

    os.makedirs(output_dir, exist_ok=True)
    save_running_stats(inp_merged,
                       os.path.join(output_dir, f"{var_name}_inp.pt"))
    save_running_stats(tgt_merged,
                       os.path.join(output_dir, f"{var_name}_tgt.pt"))
    return inp_merged, tgt_merged


def _var_name(value):
    """argparse type: validate --var-name (see ``_VAR_NAME_RE``)."""
    if not _VAR_NAME_RE.fullmatch(value):
        raise argparse.ArgumentTypeError(
            f"must be a BARRA2 variable name ([A-Za-z0-9_]+), got "
            f"{value!r}")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Merge the per-shard running statistics of a "
                    "sharded training-set build into one pooled state "
                    "(exact pooled Welford merge; fail-loud on "
                    "missing/torn/empty shard stats).")
    parser.add_argument("--var-name", required=True, type=_var_name,
                        help="BARRA2 variable name of the shards; names "
                             "the stats files <var>_inp.pt / <var>_tgt.pt "
                             "in every shard dir and in the output")
    parser.add_argument("--shard-stats-dirs", nargs="+", required=True,
                        metavar="DIR",
                        help="one directory per shard, each holding "
                             "<var>_inp.pt and <var>_tgt.pt (the "
                             "entrypoint's <tmp>/stats_<seed> dirs)")
    parser.add_argument("--output-dir", required=True,
                        help="directory receiving the merged "
                             "<var>_inp.pt / <var>_tgt.pt (created if "
                             "absent; existing files are replaced)")
    args = parser.parse_args(argv)

    inp, tgt = merge_shard_stats(args.var_name, args.shard_stats_dirs,
                                 args.output_dir)
    print(f"merged running stats for '{args.var_name}': "
          f"{len(args.shard_stats_dirs)} shard(s), "
          f"{int(inp.num_batches_tracked.item())} samples, "
          f"{inp.num_channels} input / {tgt.num_channels} target "
          f"channels -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
