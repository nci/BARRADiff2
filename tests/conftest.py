"""Shared pytest configuration for the codebase's own test suite.

Responsibilities:

* make the codebase root importable (``import training...``,
  ``import models...``) regardless of where pytest is invoked from, and
  make the data pipeline's vendored packages (``training_data_builder``,
  ``optimal_codec_qwen_vae``) importable from THIS checkout's
  ``data/src`` - the shared virtualenv carries a stale site-packages
  path file pointing at another checkout, which must never win;
* pin torch CPU threads to the PBS core allowance (sessions export
  OMP_NUM_THREADS=1, ~10x slower for torch convolutions);
* provide the shared synthetic-training-set factory the unit and
  integration tests build their fixtures on (every stored latent value
  encodes its (shard, row, channel), so index decompositions and
  normalisations are verifiable per element).

Integration tests that build real training sets with the data
pipeline's entrypoint live in
:mod:`tests.test_integration_trainer` /
:mod:`tests.test_integration_inference`; they are marked ``integration``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# ray's uv-run runtime-env replication is irrelevant here (nothing runs
# under uv) but keep the vendored suite's switch consistent in case a
# test imports ray through the builder.
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

# --- CPU threads (must run before torch is imported anywhere) -----------------
if "OMP_NUM_THREADS" not in os.environ or os.environ["OMP_NUM_THREADS"] == "1":
    os.environ["OMP_NUM_THREADS"] = os.environ.get("PBS_NCPUS", "4")

CODEBASE_ROOT = Path(__file__).resolve().parents[1]
if str(CODEBASE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODEBASE_ROOT))

# THIS checkout's data pipeline packages must shadow any stale
# site-packages path file of the shared virtualenv.
DATA_SRC = CODEBASE_ROOT / "data" / "src"
if str(DATA_SRC) not in sys.path:
    sys.path.insert(0, str(DATA_SRC))


def _pin_torch_threads() -> None:
    """Pin torch CPU threads to the cgroup/PBS allowance (default 1 is
    ~10x slower - the same pinning the vendored data suite does)."""
    import torch

    requested = os.environ.get("OMP_NUM_THREADS") or os.environ.get("PBS_NCPUS") or "8"
    try:
        threads = max(1, min(int(requested), 12))
        torch.set_num_threads(threads)
    except (TypeError, ValueError):
        pass


_pin_torch_threads()


# ---------------------------------------------------------------------------
# Synthetic sharded training sets (the analytic oracle of the unit tests)
# ---------------------------------------------------------------------------

#: Channel geometry of the real training sets (3 input fields x 64 VAE
#: latent channels; 64 target channels).  The synthetic factory uses the
#: same counts so the unit tests exercise the real shapes.
SYNTH_INPUT_CHANNELS = 192
SYNTH_TARGET_CHANNELS = 64


def build_synthetic_sharded_set(root, seeds=(0, 100), rows=3,
                                input_channels=SYNTH_INPUT_CHANNELS,
                                target_channels=SYNTH_TARGET_CHANNELS,
                                h=4, w=4, var="tas"):
    """Build a miniature sharded training set in the builder's exact
    layout: zarr stores zipped (dotfiles included - the layout
    `zip ... *` corrupts), one per seed, plus per-variable pooled
    running stats merged over every shard's rows (a numpy oracle,
    independent of the code under test).

    Every stored value encodes its (shard, row, channel) so the
    dataset's index decomposition is verifiable per element.

    Returns ``(root, inputs, targets)``: the root path plus the raw
    (un-normalised) stored arrays per shard.
    """
    import shutil

    import numpy as np
    import torch
    import zarr
    from training_data_builder.build_training_set import (
        RunningStats, init_schema, save_running_stats,
    )

    root = Path(root)
    (root / "data").mkdir(parents=True)
    inputs, targets = [], []
    for seed in seeds:
        store_dir = root / f"store_{seed}" / var
        init_schema(str(store_dir), rows, input_channels, target_channels,
                    h, w, attrs={"var_name": var})
        inp = np.empty((rows, input_channels, h, w), dtype=np.float32)
        tgt = np.empty((rows, target_channels, h, w), dtype=np.float32)
        for i in range(rows):
            inp[i] = (seed + 1) * 1000.0 + i * 10.0 + \
                np.arange(input_channels, dtype=np.float32)[:, None, None]
            tgt[i] = -(seed + 1) * 100.0 + i * 5.0 + \
                np.arange(target_channels, dtype=np.float32)[:, None, None]
        with zarr.open(str(store_dir), "a") as ds:
            ds["input"][:] = inp
            ds["target"][:] = tgt
        # zip from INSIDE the store so the v2 dotfile metadata travels
        # (`zip ... *` skips .zgroup/.zarray/.zattrs and nothing can
        # reopen the store)
        zip_path = shutil.make_archive(
            str(root / "data" / f"{var}.{seed}.zarr"), "zip",
            root_dir=str(store_dir))
        inputs.append(inp)
        targets.append(tgt)
        shutil.rmtree(root / f"store_{seed}")

    stats_dir = root / "stats"
    stats_dir.mkdir(exist_ok=True)
    for suffix, arrays, channels in (("inp", inputs, input_channels),
                                     ("tgt", targets, target_channels)):
        stats = RunningStats(channels)
        for arr in arrays:            # fold in shard order
            for row in arr:
                stats.update(row)
        save_running_stats(stats, stats_dir / f"{var}_{suffix}.pt")
    return root, inputs, targets


@pytest.fixture()
def synth_sharded_set(tmp_path):
    """A small synthetic sharded training set (one variable, 2 shards x
    3 rows) built by :func:`build_synthetic_sharded_set`."""
    root, inputs, targets = build_synthetic_sharded_set(tmp_path / "set")
    return root, inputs, targets


# ---------------------------------------------------------------------------
# Synthetic ERA5/BARRA-C2 trees + tiny VAE (the inference-side fixtures)
# ---------------------------------------------------------------------------

# The synthetic-tree factory of the vendored data suite, imported the
# same way the vendored tests import it.
sys.path.insert(0, str(CODEBASE_ROOT / "data" / "tests"))
from generate_synthetic_datasets import write_synthetic_tree  # noqa: E402


@pytest.fixture(scope="session")
def synth_tree(tmp_path_factory):
    """A clean synthetic ERA5 + BARRA-C2 tree (tas + uas, 3 hours).

    Reused from the data pipeline's own suite (identical factory,
    identical analytic fields) so the inference tests run against the
    same oracle the training-set builder tests use: every field value
    is a closed-form function of (lon, lat, time), and the tree follows
    the real netCDF path conventions without the multi-TB datasets.
    """
    root = tmp_path_factory.mktemp("synth-tree")
    return write_synthetic_tree(root, variables=("tas", "uas"))


@pytest.fixture(scope="session")
def tiny_vae():
    """A 2-level random-weight continuous VAE (2x compression).

    The identical seeded construction the data pipeline's suite uses
    (same seed, same config): inference tests must run the REAL model
    class so shape/dtype/channel handling is exercised end-to-end
    without the 1.35 GB checkpoint.
    """
    import torch

    from optimal_codec_qwen_vae.qwen_vae import QwenImage21VAE, QwenImage21VAEConfig

    torch.manual_seed(0)
    cfg = QwenImage21VAEConfig(
        base_dim=16, decoder_base_dim=16, dim_mult=[2, 2],
        temperal_downsample=[False], scale_factor_spatial=2,
        scale_factor_temporal=1,
    )
    return QwenImage21VAE(cfg).eval()


@pytest.fixture()
def tiny_runner(tiny_vae):
    """A VAE runner on the tiny VAE (no fixed input size, no prints)."""
    from optimal_codec_qwen_vae import QwenVAERunner

    return QwenVAERunner(vae=tiny_vae, expected_size=None, batch_size=2,
                         verbose=False)


@pytest.fixture()
def synth_env(synth_tree, monkeypatch):
    """Point the TDB_* dataset-root overrides at the synthetic tree and
    select the tiny-VAE smoke mode - the same environment the data
    pipeline's builder tests run under (the roots resolve at call
    time)."""
    for key, value in synth_tree["env"].items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("TDB_USE_TINY_VAE", "1")
    return synth_tree


def write_identity_stats(stats_root, in_channels, out_channels):
    """Write well-formed running-stats files in the real state-dict
    format with unit variance / zero mean - a neutral normalisation for
    structural tests (a zero-VARIANCE file is deliberately invalid: it
    would divide by zero, which load_latent_stats must reject)."""
    import torch

    stats_root = Path(stats_root)
    stats_root.mkdir(parents=True, exist_ok=True)
    for suffix, channels in (("inp", in_channels), ("tgt", out_channels)):
        state = {
            "running_mean": torch.zeros(channels, dtype=torch.float64),
            "running_var": torch.ones(channels, dtype=torch.float64),
            "num_batches_tracked": torch.tensor(2, dtype=torch.int64),
            "num_values_tracked": torch.tensor(32, dtype=torch.int64),
        }
        torch.save(state, stats_root / f"tas_{suffix}.pt")
    return stats_root


# ---------------------------------------------------------------------------
# Integration fixtures (built only when the integration tests request
# them; everything lives under $PBS_JOBFS and is NEVER committed)
# ---------------------------------------------------------------------------

#: How long the fixture generator / one shell-entrypoint invocation may
#: take before the test fails loudly (a hung entrypoint must fail the
#: suite, not hang it).
INTEGRATION_BUILD_TIMEOUT = 1800
INTEGRATION_TRAIN_TIMEOUT = 1500

#: The integration geometry: small but realistic.  The integration set
#: stores 256-crop latents at 2x compression (128x128); patch_size 8
#: gives a 16x16 token grid; hidden 64 with 8 heads keeps the RoPE
#: axis split valid (head width 8 -> four axes of width 2).  Ten steps
#: x (2 batch x 2 rounds x 4 ranks) = 160 consumed samples of the
#: 800-sample set: enough for a visible loss decrease at a 1e-3 peak
#: learning rate, fast enough for a CPU session.
INTEGRATION_MODEL_ARGS = [
    "--model-hidden", "64",
    "--model-heads", "8",
    "--model-depth", "1",
    "--model-depth-single", "2",
    "--model-patch-size", "8",
    "--model-time-embed-dim", "64",
    "--ema-halflife-steps", "4",
    "--ema-update-every-n-steps", "2",
    "--base-lr", "1e-3",
]


@pytest.fixture(scope="session")
def integration_training_set():
    """The REAL integration training set (tas + uas, 2 shards x 200
    samples each) built by the REAL data-pipeline entrypoint, under
    $PBS_JOBFS.  Idempotent: an existing complete set is reused (the
    committed generator script is the single source of this fixture)."""
    import subprocess

    from generate_integration_fixtures import (default_output_root,
                                               training_set_is_complete)

    root = default_output_root()
    if not training_set_is_complete(root):
        env = dict(os.environ)
        # the builder spawns ~8 VAE workers; one or two compute threads
        # each is the right budget on a 12-core session
        env["OMP_NUM_THREADS"] = "2"
        proc = subprocess.run(
            [sys.executable, "tests/generate_integration_fixtures.py"],
            cwd=CODEBASE_ROOT, env=env, timeout=INTEGRATION_BUILD_TIMEOUT)
        assert proc.returncode == 0, \
            "the integration training-set generator failed"
    assert training_set_is_complete(root)
    return root


@pytest.fixture(scope="session")
def trained_run(integration_training_set, tmp_path_factory):
    """One short REAL training run through ``bash run_trainer.sh``: 4
    processes on a 2x2 (replicate x shard) mesh, 10 optimizer steps on
    the integration set - the run the trainer-side and inference-side
    integration tests share (built once per session).

    Returns ``(run_dir, output)``: the run directory (checkpoint layout
    + metrics.jsonl) and the combined entrypoint output (the evidence
    the mesh/process assertions read).
    """
    import subprocess

    out_root = tmp_path_factory.mktemp("integration_trainer")
    run_dir = out_root / "it-train"
    env = _trainer_env(integration_training_set, out_root)
    _run_trainer(env, run_dir, total_steps=10,
                 dataset_root=integration_training_set)
    output = (run_dir / "entrypoint.log").read_text()
    return run_dir, output


def _trainer_env(dataset_root, out_root):
    """The environment every integration trainer invocation uses: 4
    processes (LOCAL_WORLD_SIZE) on ONE node, three compute threads per
    rank on a 12-core session.

    CUDA is masked: this is the CPU end-to-end suite (the assertions
    pin the CPU device mesh, and the geometry is sized for a CPU
    session).  Without the mask a GPU node's training_loop would
    resolve cuda, and the 4 ranks would each grab a GPU for a tiny
    model - a different (and GPU-hogging) test than designed.  The GPU
    entrypoint path is covered by the dedicated CUDA suites
    (tests/test_gpu_rank_pinning.py) instead.

    The session's PBS GPU/node topology is masked for the same reason:
    a GPU session exports PBS_NGPUS/PBS_NNODES/PBS_NODEFILE, and the
    launcher would then size the local world from the session's GPUs
    (8/2 = 4 ranks) and fan out over mpirun - a different (and
    node-hogging) test than designed.  Without them the launcher takes
    its single-node CPU smoke path: LOCAL_WORLD_SIZE processes, direct
    torchrun.

    All other run settings travel as trainer.py CLI flags (see
    _run_trainer): run_trainer.sh injects no arguments of its own."""
    env = dict(os.environ)
    env.update(
        LOCAL_WORLD_SIZE="4",
        OMP_NUM_THREADS="3",
        CUDA_VISIBLE_DEVICES="",
    )
    for var in ("PBS_NGPUS", "PBS_NNODES", "PBS_NODEFILE"):
        env.pop(var, None)
    return env


def _run_trainer(env, run_dir, total_steps, dataset_root, extra_args=()):
    """Invoke ``bash run_trainer.sh`` (the production entrypoint) with
    the small-but-realistic integration geometry; the full output is
    kept next to the run for the assertions to read.

    The dataset/run-directory/batch geometry that previous versions of
    the launcher read from BARRADIFF_* environment variables are plain
    trainer.py flags now - the script injects nothing itself."""
    import subprocess

    args = [
        "--dataset-path", str(dataset_root),
        "--run-dir", str(run_dir),
        "--batch-gpu", "2",
        "--grad-accumulation", "2",
        "--model-shards", "2",
        "--total-training-steps", str(total_steps),
        "--status-every-n-steps", "1",
        "--checkpoint-every-n-steps", "5",
        "--dataloader-num-workers", "0",
        *INTEGRATION_MODEL_ARGS,
        *extra_args,
    ]
    proc = subprocess.run(
        ["bash", "run_trainer.sh", *args],
        cwd=CODEBASE_ROOT, env=env, capture_output=True, text=True,
        timeout=INTEGRATION_TRAIN_TIMEOUT)
    (run_dir).mkdir(parents=True, exist_ok=True)
    (run_dir / "entrypoint.log").write_text(proc.stdout + proc.stderr)
    assert proc.returncode == 0, \
        f"run_trainer.sh failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-2000:]}"
    return proc
