"""Shared pytest fixtures for the training-data-builder test suite.

Design notes:

* ``PBS`` sessions export ``OMP_NUM_THREADS=1``, which makes torch
  convolutions crawl (~10x slowdown measured in the vendored library's
  development); pin to the PBS core allowance instead.
* The synthetic-dataset fixtures (``synth_tree`` / ``synth_tree_nan``)
  write miniature but structurally faithful ERA5 + BARRA-C2 trees with
  *analytic* fields (see ``generate_synthetic_datasets.py``) under the
  pytest temp root - never ``$HOME`` (limited disk).
* The pretrained Qwen-Image-2.1 VAE checkpoint is ~1.35 GB; tests that
  need real weights are marked ``qwenvae`` and skip when it is absent.
* Tests that need the real /g/data datasets are marked ``barra`` and skip
  when the roots are absent.
* Shared helpers live in ``helpers.py`` (NOT in this conftest: the
  vendored suite under ``tests/vendor`` has its own ``conftest.py``, and a
  bare ``import conftest`` from test modules would bind to whichever
  conftest happens to be first on ``sys.path``).
"""

from __future__ import annotations

import os
from pathlib import Path

# ray's uv-run runtime-env replication breaks worker startup with this
# project's shared symlinked venv (see build_training_set.py for the
# full diagnosis); disable it before anything imports ray.
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import pytest  # noqa: E402

# --- CPU threads (must run before torch is imported anywhere) -----------------
if "OMP_NUM_THREADS" not in os.environ or os.environ["OMP_NUM_THREADS"] == "1":
    os.environ["OMP_NUM_THREADS"] = os.environ.get("PBS_NCPUS", "4")

from optimal_codec_qwen_vae.runner import DEFAULT_VAE_CKPT_PATH

CHECKPOINT = Path(os.environ.get("QWEN_VAE_CKPT_PATH", DEFAULT_VAE_CKPT_PATH))
CHECKPOINT_EXISTS = CHECKPOINT.is_file()

requires_checkpoint = pytest.mark.skipif(
    not CHECKPOINT_EXISTS,
    reason=f"pretrained checkpoint not found at {CHECKPOINT}; set $QWEN_VAE_CKPT_PATH "
    "or download vae/diffusion_pytorch_model.safetensors from Qwen/Qwen-Image-2.1",
)

_BARRA_1HR = Path(os.environ.get(
    "TDB_BARRA2_1HR_ROOT",
    "/g/data/ob53/BARRA2/output/reanalysis/AUST-04/BOM/ERA5/historical/"
    "hres/BARRA-C2/v1/1hr"))
BARRA_EXISTS = (_BARRA_1HR / "tas" / "latest").is_dir()

requires_barra = pytest.mark.skipif(
    not BARRA_EXISTS,
    reason=f"BARRA-C2 dataset not found at {_BARRA_1HR}; set $TDB_BARRA2_1HR_ROOT",
)


def _pin_torch_threads() -> None:
    """Pin torch CPU threads to the cgroup/PBS allowance (default 1 is slow)."""
    import torch

    requested = os.environ.get("OMP_NUM_THREADS") or os.environ.get("PBS_NCPUS") or "8"
    try:
        threads = max(1, min(int(requested), 12))
        torch.set_num_threads(threads)
    except (TypeError, ValueError):
        pass


_pin_torch_threads()


# --- synthetic dataset trees (the analytic testing oracles) -------------------


@pytest.fixture(scope="session")
def synth_tree(tmp_path_factory):
    """A clean synthetic ERA5 + BARRA-C2 tree (tas + ta850, 3 hours).

    Defect risk mitigated: ``get_training_sample``/builder tests must not
    depend on the multi-terabyte real datasets (slow, sometimes absent) -
    but they must still exercise the *real* netCDF path conventions,
    grid orders and file naming.  Built once per session; every field is
    a closed-form function of (lon, lat, time) so crops have exact
    expected values.
    """
    from generate_synthetic_datasets import write_synthetic_tree

    root = tmp_path_factory.mktemp("synth-tree")
    return write_synthetic_tree(root)


@pytest.fixture(scope="session")
def synth_tree_nan(tmp_path_factory):
    """Like ``synth_tree`` but with an 8x8 NaN block injected into ``tas``.

    Defect risk mitigated: the NaN-imputation contract of
    ``get_training_sample`` (patch-median impute, then 0-fill) must engage
    on real NaN-bearing input - BARRA fields (e.g. mrsos) do contain NaN
    over ocean, and a pipeline that lets NaN reach the codec/VAE produces
    silently-wrong latents (the codec propagates NaN; the runner fills
    them only at the model boundary).
    """
    from generate_synthetic_datasets import write_synthetic_tree

    root = tmp_path_factory.mktemp("synth-tree-nan")
    return write_synthetic_tree(root, nan_block=(64, 96, 8, 8))


# --- VAE fixtures --------------------------------------------------------------


@pytest.fixture(scope="session")
def tiny_vae():
    """A 2-level random-weight Qwen-Image-2.1 VAE (2x compression).

    Defect risk mitigated: builder/latent-encoding contract tests must not
    depend on the 1.35 GB checkpoint (slow, possibly absent) - but they
    must still run the *real* model class so shape/dtype/channel handling
    is exercised end-to-end.  Seeded for reproducibility.
    (dim_mult=[2,2], not [1,2]: the final encoder level's AvgDown3D
    requires in % out == 0 - a lesson from the vendored library.)
    """
    import torch

    from optimal_codec_qwen_vae.qwen_vae import QwenImage21VAE, QwenImage21VAEConfig

    torch.manual_seed(0)
    cfg = QwenImage21VAEConfig(
        base_dim=16, decoder_base_dim=16, dim_mult=[2, 2],
        temperal_downsample=[False], scale_factor_spatial=2,
        scale_factor_temporal=1,
    )
    vae = QwenImage21VAE(cfg).eval()
    return vae


@pytest.fixture()
def tiny_runner(tiny_vae):
    """A QwenVAERunner on the tiny VAE (no fixed input size, no prints)."""
    from optimal_codec_qwen_vae import QwenVAERunner

    return QwenVAERunner(vae=tiny_vae, expected_size=None, batch_size=2,
                         verbose=False)


@pytest.fixture(scope="session")
def real_vae():
    """The pretrained 331M-parameter checkpoint (session-scoped load)."""
    if not CHECKPOINT_EXISTS:
        pytest.skip(f"Qwen-Image-2.1 VAE checkpoint not available at {CHECKPOINT} "
                    "(set QWEN_VAE_CKPT_PATH)")
    import torch

    from optimal_codec_qwen_vae.qwen_vae import QwenImage21VAE

    torch.manual_seed(0)
    vae = QwenImage21VAE().load_checkpoint(CHECKPOINT)
    return vae.eval()


@pytest.fixture(scope="session")
def real_runner_256(real_vae):
    """Protocol-configured runner: strict 256x256, rgb_opaque (the default,
    measured-best grey adaptation)."""
    from optimal_codec_qwen_vae import QwenVAERunner

    return QwenVAERunner(vae=real_vae, channel_mode="rgb_opaque",
                         expected_size=256, verbose=False)


def pytest_configure(config):
    for marker in ("qwenvae", "barra", "ray"):
        config.addinivalue_line("markers", marker)
