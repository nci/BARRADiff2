"""End-to-end integration tests for the INFERENCE entrypoint.

``bash run_inference.sh`` is the production path: it loads the trained
network from the checkpoint layout the trainer wrote (rebuilt from the
recorded architecture, EMA weights by default), encodes the
conditioning tiles of the target time with the training protocol,
integrates the rectified-flow ODE with classifier-free guidance, decodes
through the VAE + optimal codec, blends the tiles and saves the
prediction.

The test runs it against the checkpoint of the shared integration
trainer run (``bash run_trainer.sh``, 4 processes / 2x2 mesh, 10 steps
on the real integration training set) and the synthetic data trees the
training set was built from (the tiny seeded VAE, so no 1.35 GB
checkpoint is needed).  What is pinned:

* the shell entrypoint works end to end: environment plumbing, CLI
  parsing, checkpoint resolution of a REAL run directory, and the
  default-EMA loading;
* the guided sampler runs through the trained network without dtype,
  shape or finiteness defects and produces the full-domain prediction
  file in the contracted layout;
* the training set's own latent statistics are accepted by the
  inference-side normalisation (the train/inference channel contract).
"""

from __future__ import annotations

import os
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import CODEBASE_ROOT

pytestmark = pytest.mark.integration

#: The prediction time (inside the synthetic trees' 3-hour window).
VAR_TIME = "2022-01-01T01:00:00"

#: The synthetic AUST-04 domain the integration fixtures encode.
DOMAIN_SHAPE = (288, 320)


class TestInferenceEntrypoint:
    def test_run_inference_against_trained_checkpoint(
            self, trained_run, integration_training_set, tmp_path):
        """The full production path on a really-trained network: the
        entrypoint must resolve the run directory (not a bare file),
        rebuild the network from the checkpoint's recorded
        architecture, load the EMA weights by default, sample WITH
        guidance (the script's default 2.5) and save a finite
        full-domain prediction.  A defect anywhere in the chain - a
        checkpoint-format drift, a normalisation mismatch with the
        training stats, a tile-grid hole, a dtype leak into the VAE -
        shows up here as a crash or a non-finite/wrong-shaped field."""
        run_dir, _ = trained_run
        dataset_root = Path(integration_training_set)

        # The synthetic data trees the training set was built from (the
        # inference path re-reads the ERA5/BARRA-C2 fields of the query
        # time through the same loaders the builder used).
        from generate_integration_fixtures import build_synth_tree
        synth_env = build_synth_tree(dataset_root)

        out_root = tmp_path / "inference_out"
        env = dict(os.environ)
        env.update(synth_env)
        env.update(
            BARRADIFF_DATA_PATH=str(dataset_root),
            BARRADIFF_INFERENCE_ROOT=str(out_root),
            BARRADIFF_EXPERIMENT="it-infer",
            INFERENCE_STEPS="2",
            MPLBACKEND="Agg",
            # the CPU end-to-end suite (see conftest._trainer_env): the
            # same deterministic device on every session type
            CUDA_VISIBLE_DEVICES="",
        )

        proc = subprocess.run(
            ["bash", "run_inference.sh", "--net", str(run_dir)],
            cwd=CODEBASE_ROOT, env=env, capture_output=True, text=True,
            timeout=1500)
        assert proc.returncode == 0, \
            f"run_inference.sh failed:\n{proc.stdout[-3000:]}" \
            f"\n{proc.stderr[-2000:]}"

        pred_path = (out_root / "it-infer" / VAR_TIME / "data" /
                     "tas_preds-cfg2.5-ema.pth")
        assert pred_path.is_file(), \
            f"no prediction file under {out_root / 'it-infer' / VAR_TIME}"
        saved = torch.load(pred_path, weights_only=False)
        assert saved["barra2_var"] == "tas"
        assert saved["era5_var"] == "2t"
        assert saved["time"] == datetime.fromisoformat(VAR_TIME)
        pred = saved["prediction"]
        assert pred.shape == DOMAIN_SHAPE
        assert pred.dtype == np.float32
        assert np.isfinite(pred).all()
