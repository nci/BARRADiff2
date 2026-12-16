"""Build the integration-test training set for ``tas`` and ``uas``.

The end-to-end integration tests (``test_integration_trainer.py`` /
``test_integration_inference.py``) must run against a REAL training
set produced by the REAL data-pipeline entrypoint - but a small one,
so the suite stays runnable on a CPU session:

* variables ``tas`` and ``uas`` (a temperature and a wind variable, so
  both field families are exercised);
* 2 shards per variable (the sharded-set layout, incl. the pooled
  running-stats merge across shards), 200 training samples per shard;
* the synthetic ERA5 + BARRA-C2 trees and the seeded tiny VAE of the
  vendored data-pipeline test suite (structurally faithful layout and
  protocol, minutes instead of hours; the real checkpoint path is
  unchanged - only the VAE weights and the data source are the test
  doubles);
* the full ``data/scripts/run_build_sharded_training_set.sh``
  entrypoint is invoked verbatim per variable (ray cluster lifecycle,
  shard zip + verify, stats merge - the production wiring).

The built training set is NEVER committed: it lands under
``$PBS_JOBFS`` (or ``$TMPDIR``) - re-buildable at any time from this
script.  The script is idempotent: an existing complete set (both
variables, 2 shards x 200 rows each, plus stats) is reused.

Usage::

    python tests/generate_integration_fixtures.py [--output-root DIR] [--force]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

CODEBASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODEBASE_ROOT / "data" / "tests"))
sys.path.insert(0, str(CODEBASE_ROOT / "data" / "src"))

#: The integration contract: variables, shards per variable, rows per shard.
INTEGRATION_VARIABLES = ("tas", "uas")
INTEGRATION_SEEDS = "0 100"
INTEGRATION_SAMPLES_PER_SHARD = 200
INTEGRATION_SHARDS_PER_VAR = len(INTEGRATION_SEEDS.split())

#: The synthetic trees cover these hours of 2022-01-01 (the sampler
#: window must not reach outside them).
SYNTH_START = "2022-01-01T00:00:00"
SYNTH_END = "2022-01-01T02:00:00"
SYNTH_PROBE_TIME = "2022-01-01T01:00:00"

#: The builder entrypoint (run verbatim - the production wiring).
ENTRYPOINT = CODEBASE_ROOT / "data" / "scripts" / "run_build_sharded_training_set.sh"


def default_output_root() -> Path:
    """Where the training set lands: $PBS_JOBFS (never $HOME - limited
    inodes), falling back to $TMPDIR then a local tmp."""
    for key in ("PBS_JOBFS", "TMPDIR", "TEMP", "TMP"):
        value = os.environ.get(key)
        if value and Path(value).is_dir():
            return Path(value) / "barradiff_integration_training_data"
    return Path("/tmp") / "barradiff_integration_training_data"


def build_synth_tree(output_root: Path) -> dict:
    """Write the synthetic ERA5 + BARRA-C2 trees for the integration
    variables (idempotent: reused when already complete)."""
    from generate_synthetic_datasets import SYNTH_VARIABLES, write_synthetic_tree

    missing = [v for v in INTEGRATION_VARIABLES if v not in SYNTH_VARIABLES]
    if missing:
        raise RuntimeError(
            f"the synthetic generator does not know the integration "
            f"variables {missing}")

    marker = output_root / "synth_tree_done"
    if marker.is_file():
        print(f"[fixtures] synthetic tree already present: {output_root}")
    else:
        info = write_synthetic_tree(output_root / "synth_tree",
                                    variables=INTEGRATION_VARIABLES)
        marker.write_text("done")
        print(f"[fixtures] synthetic tree written: {info['root']}")

    # env for the data pipeline: point the TDB_* roots at the synthetic
    # tree and select the tiny seeded VAE (the vendored suite's own
    # smoke mode).
    env = {}
    for key in ("TDB_BARRA2_1HR_ROOT", "TDB_BARRA2_FX_ROOT",
                "TDB_ERA5_SINGLE_LEVELS_ROOT", "TDB_ERA5_PRESSURE_LEVELS_ROOT"):
        env[key] = str(output_root / "synth_tree" / {
            "TDB_BARRA2_1HR_ROOT": "barra2/1hr",
            "TDB_BARRA2_FX_ROOT": "barra2/fx",
            "TDB_ERA5_SINGLE_LEVELS_ROOT": "era5/sfc",
            "TDB_ERA5_PRESSURE_LEVELS_ROOT": "era5/pl",
        }[key])
    env["TDB_USE_TINY_VAE"] = "1"
    env["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
    env["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] = "0"
    return env


def training_set_is_complete(root: Path) -> bool:
    """The rebuild-skip contract: every shard of every variable exists
    with the right row count, plus the merged stats files."""
    import zarr

    for var in INTEGRATION_VARIABLES:
        for seed in INTEGRATION_SEEDS.split():
            shard = root / "data" / f"{var}.{seed}.zarr.zip"
            if not shard.is_file():
                return False
            try:
                with zarr.open(str(shard)) as ds:
                    if ds["input"].shape[0] != INTEGRATION_SAMPLES_PER_SHARD:
                        return False
            except Exception:
                return False
        for side in ("inp", "tgt"):
            if not (root / "stats" / f"{var}_{side}.pt").is_file():
                return False
    return True


def build_training_set(output_root: Path, synth_env: dict,
                       max_workers: int) -> None:
    """Run the data pipeline's sharded-training-set entrypoint per
    variable (2 shards x 200 samples, tiny VAE, synthetic trees)."""
    if training_set_is_complete(output_root):
        print(f"[fixtures] training set already complete: {output_root}")
        return

    env = dict(os.environ)
    env.update(synth_env)
    # THIS checkout's data/src must win over the shared virtualenv's
    # stale site-packages path file (which points at another checkout's
    # identical copy) - PYTHONPATH precedes site-packages.
    env["PYTHONPATH"] = str(CODEBASE_ROOT / "data" / "src")
    # uv (the entrypoint invokes `uv run --no-sync`) must be resolvable;
    # the session PATH normally has it.
    if subprocess.run(["bash", "-c", "command -v uv"], env=env,
                      capture_output=True).returncode != 0:
        raise RuntimeError(
            "uv is not on PATH - the sharded-training-set entrypoint "
            "needs it (it runs the builder through the pre-provisioned "
            "virtualenv via `uv run --no-sync`)")

    for var in INTEGRATION_VARIABLES:
        print(f"[fixtures] building training set for {var}: "
              f"{INTEGRATION_SHARDS_PER_VAR} shards x "
              f"{INTEGRATION_SAMPLES_PER_SHARD} samples")
        cmd = [
            "bash", str(ENTRYPOINT),
            "--var-name", var,
            "--num-samples-per-shard", str(INTEGRATION_SAMPLES_PER_SHARD),
            "--output-root", str(output_root),
            "--seed-list", INTEGRATION_SEEDS,
            "--start-time", SYNTH_START,
            "--end-time", SYNTH_END,
            "--max-workers", str(max_workers),
            "--patch-size", "256",
            "--shape-probe-time", SYNTH_PROBE_TIME,
        ]
        result = subprocess.run(cmd, env=env)
        if result.returncode != 0:
            raise RuntimeError(
                f"the training-set entrypoint failed for {var} "
                f"(exit {result.returncode})")

    if not training_set_is_complete(output_root):
        raise RuntimeError(
            f"the entrypoint reported success but {output_root} is not a "
            "complete training set - refusing to let the integration "
            "tests run against a half-built fixture")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default=str(default_output_root()),
                        help="where the training set is built "
                             "(default: $PBS_JOBFS)")
    parser.add_argument("--max-workers", type=int,
                        default=min(8, int(os.environ.get("PBS_NCPUS", "8"))),
                        help="VAE workers per builder run")
    parser.add_argument("--force", action="store_true",
                        help="rebuild even if a complete set exists")
    args = parser.parse_args(argv)

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    if args.force and training_set_is_complete(output_root):
        import shutil
        shutil.rmtree(output_root)
        output_root.mkdir(parents=True)

    synth_env = build_synth_tree(output_root)
    build_training_set(output_root, synth_env, args.max_workers)

    print(f"[fixtures] integration training set ready: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
