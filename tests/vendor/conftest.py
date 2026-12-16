"""Pytest configuration for the vendored rectified-flow / DiT test suite.

Kept beside the vendored tests it configures (instead of the parent
conftest) so the vendored suite stays a self-contained unit: the
fixtures below are the exact ones the vendored tests were written
against.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

# The vendored packages live inside this codebase (models.dit,
# training.rectified_flow); the codebase root is made importable from
# here too so the vendored tests run even when pytest is invoked
# directly on this directory.
CODEBASE_ROOT = Path(__file__).resolve().parents[2]
if str(CODEBASE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODEBASE_ROOT))


@pytest.fixture()
def make_generator():
    """Factory for seeded, reproducible ``torch.Generator``s.

    All stochastic tests draw through a seeded generator instead of the
    global RNG so failures are exactly reproducible and tests cannot
    interfere with each other through global state.
    """

    def _make(seed: int = 0) -> torch.Generator:
        gen = torch.Generator()
        gen.manual_seed(seed)
        return gen

    return _make


@pytest.fixture()
def device() -> str:
    """Device the implementation is exercised on.

    The library must support CUDA and CPU; in CPU-only sessions the CUDA
    legs are skipped rather than deleted, so they run on GPU machines.
    """
    return "cuda" if torch.cuda.is_available() else "cpu"
