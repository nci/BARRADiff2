"""Shared pytest fixtures: thread pinning, tiny/real VAEs, runners, BARRA cache.

Notes:
* The pretrained checkpoint is ~1.35 GB; tests that need real weights are
  marked ``qwenvae`` and skipped (with an explicit reason) when it is absent,
  so the suite remains runnable on machines without the download.  Point the
  environment variable ``QWEN_VAE_CKPT_PATH`` at
  ``diffusion_pytorch_model.safetensors`` to override the default location.
* BARRA-C2 tests are marked ``barra`` and skip when the dataset root is
  absent (override with ``$BARRA_C2_ROOT``).
* The VAE (331M parameters) is loaded once per test session.
* CPU thread pinning: PBS sessions export ``OMP_NUM_THREADS=1`` by default,
  which makes convolutions crawl (~10x slowdown measured); pin to
  ``$PBS_NCPUS`` (capped) instead.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

# --- CPU threads -----------------------------------------------------------
if "OMP_NUM_THREADS" not in os.environ or os.environ["OMP_NUM_THREADS"] == "1":
    os.environ["OMP_NUM_THREADS"] = os.environ.get("PBS_NCPUS", "4")

from optimal_codec_qwen_vae.runner import DEFAULT_VAE_CKPT_PATH

CHECKPOINT = Path(os.environ.get("QWEN_VAE_CKPT_PATH", DEFAULT_VAE_CKPT_PATH))
CHECKPOINT_EXISTS = CHECKPOINT.is_file()

from optimal_codec_qwen_vae.barra import BARRA_ROOT

BARRA_EXISTS = (BARRA_ROOT / "tas" / "latest").is_dir()

requires_checkpoint = pytest.mark.skipif(
    not CHECKPOINT_EXISTS,
    reason=f"pretrained checkpoint not found at {CHECKPOINT}; set $QWEN_VAE_CKPT_PATH "
    "or download vae/diffusion_pytorch_model.safetensors from Qwen/Qwen-Image-2.1",
)
requires_barra = pytest.mark.skipif(
    not BARRA_EXISTS,
    reason=f"BARRA-C2 dataset not found at {BARRA_ROOT}; set $BARRA_C2_ROOT",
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


@pytest.fixture(scope="session")
def tiny_vae():
    """A 2-level random-weight Qwen-Image-2.1 VAE (2x compression).

    Defect risk mitigated: runner/pipeline contract tests must not depend on
    the 1.35 GB checkpoint (slow, possibly absent) — but they must still run
    the *real* model class so shape/dtype/channel handling is exercised
    end-to-end.  Seeded for reproducibility.  (dim_mult=[2,2], not [1,2]:
    the final encoder level's AvgDown3D requires in % out == 0.)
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


@pytest.fixture(scope="session")
def barra_cache():
    """A load-once BARRA-C2 dataset cache (skipped when the tree is absent)."""
    if not BARRA_EXISTS:
        pytest.skip(f"BARRA-C2 dataset not available at {BARRA_ROOT} "
                    "(set BARRA_C2_ROOT)")
    from optimal_codec_qwen_vae.barra import BarraFieldCache

    return BarraFieldCache()


def pytest_configure(config):
    for marker in ("qwenvae", "barra"):
        config.addinivalue_line("markers", marker)
