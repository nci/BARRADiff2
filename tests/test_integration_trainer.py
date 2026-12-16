"""End-to-end integration tests for the TRAINING entrypoint.

``bash run_trainer.sh`` is the production path: torchrun (the single-
node fallback of the multi-node launcher) starts 4 worker processes,
each running ``trainer.py`` -> ``configs.load_config`` -> the FSDP2
training loop on the REAL integration training set (tas + uas, 2
shards x 200 samples per variable, built by the real data-pipeline
entrypoint - see ``tests/generate_integration_fixtures.py``).

What these tests pin beyond the unit suites:

* the SHELL entrypoint works end to end - environment plumbing, CLI
  parsing, torchrun rendezvous, 4 processes forming the 2x2
  (replicate x shard) mesh;
* the training actually LEARNS on the real latent set (the loss
  decreases over the steps);
* the checkpoint cadence writes the contracted layout, the EMA really
  tracks (its weights differ from the model's), and the infinite
  sampler's global position bookkeeping advances exactly;
* a run interrupted at step N and resumed to step M lands on
  BIT-IDENTICAL checkpoint files to an uninterrupted M-step run -
  through the entrypoint, i.e. every layer a production resume goes
  through (the trainer-level reduction of the same guarantee is pinned
  by the FSDP suite).

The distributed-semantics details (gradient-accumulation reduction
math, EMA residency modes, mixed precision) are pinned precisely by
``tests/test_fsdp_training.py``; here they surface as the observable
evidence listed above.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from conftest import _run_trainer, _trainer_env

pytestmark = pytest.mark.integration

#: The integration geometry constant: samples consumed per optimizer
#: step = batch_gpu (2) x grad_accumulation (2) x world (4) = 16.
SAMPLES_PER_STEP = 16

TOTAL_STEPS = 10
HALF_STEPS = 5


def _metrics(run_dir):
    lines = (Path(run_dir) / "metrics.jsonl").read_text().strip().splitlines()
    return {json.loads(line)["step"]: json.loads(line)["loss"]
            for line in lines}


class TestTrainerEntrypoint:
    def test_4proc_2x2_mesh_learning_run(self, trained_run):
        """The full happy path: the entrypoint must start 4 processes
        forming exactly the 2x2 (replicate x shard) mesh the production
        8-GPU layout scales, consume 16 samples per step, and - the
        point of training - the loss must DECREASE over the 10 steps on
        the real latent set.  Also pins the checkpoint cadence/layout,
        that the EMA weights really track (differ from the model's),
        and the sampler-position bookkeeping (cur_sample == steps x
        samples-per-step: the resumable stream position)."""
        run_dir, output = trained_run

        # 4 processes on the 2x2 mesh
        assert "DeviceMesh('cpu', [[0, 1], [2, 3]]" in output, \
            "the entrypoint must run 4 processes as a 2x2 " \
            "(replicate x shard) mesh"
        assert f"{SAMPLES_PER_STEP} samples/step" in output

        # the loss decreases over the training steps
        losses = _metrics(run_dir)
        assert sorted(losses) == list(range(1, TOTAL_STEPS + 1))
        head = sum(losses[s] for s in (1, 2, 3)) / 3
        tail = sum(losses[s] for s in (8, 9, 10)) / 3
        assert tail < head, \
            f"the training loss must decrease: first steps {head:.5f} " \
            f"vs last steps {tail:.5f}"

        # the checkpoint cadence wrote the contracted layout
        for step in (HALF_STEPS, TOTAL_STEPS):
            step_dir = Path(run_dir) / "dtensor_api" / str(step)
            for name in ("model_state_dict.pt", "ema_state_dict.pt.0",
                         "optim_state_dict.pt", "training_states.pt"):
                assert (step_dir / name).is_file(), (step, name)

        # the EMA really tracks: its weights differ from the model's
        step_dir = Path(run_dir) / "dtensor_api" / str(TOTAL_STEPS)
        model_sd = torch.load(step_dir / "model_state_dict.pt",
                              map_location="cpu", weights_only=True)
        ema_sd = torch.load(step_dir / "ema_state_dict.pt.0",
                            map_location="cpu", weights_only=True)
        assert set(model_sd) == set(ema_sd)
        assert any(not torch.equal(model_sd[k], ema_sd[k]) for k in model_sd)

        # the sampler bookkeeping: the global stream position advanced
        # by exactly samples-per-step per optimizer step
        states = torch.load(step_dir / "training_states.pt",
                            weights_only=False)
        assert states["cur_step"] == TOTAL_STEPS
        assert states["cur_sample"] == TOTAL_STEPS * SAMPLES_PER_STEP

    def test_resume_via_entrypoint_is_bit_identical(
            self, trained_run, integration_training_set, tmp_path):
        """THE flagship end-to-end checkpoint statement: a run stopped
        at step 5 and resumed (a fresh ``run_trainer.sh`` invocation
        with a larger --total-training-steps) must land on BIT-IDENTICAL
        checkpoint files at step 10 to the uninterrupted run - model
        weights, optimizer moments, EMA weights and the training state
        (step counter, infinite-sampler position, EMA cadence).  This
        exercises every layer a production resume goes through: the
        shell entrypoint, the CLI/config merge, checkpoint resolution,
        the state restore, and the sampler/RNG stream continuation."""
        run_a, _ = trained_run

        out_root = tmp_path / "resume_runs"
        env = _trainer_env(integration_training_set, out_root)
        run_b = out_root / "it-resume"

        _run_trainer(env, run_b, total_steps=HALF_STEPS,
                     dataset_root=integration_training_set)
        # boundary pin (no extra invocation): the interrupted run's
        # metrics log has exactly the first-half steps...
        mid_lines = (run_b / "metrics.jsonl").read_text().strip().splitlines()
        assert len(mid_lines) == HALF_STEPS
        assert {json.loads(l)["step"] for l in mid_lines} == \
            set(range(1, HALF_STEPS + 1))

        _run_trainer(env, run_b, total_steps=TOTAL_STEPS,
                     dataset_root=integration_training_set)

        # the resumed run's own log must show the resume
        output = (run_b / "entrypoint.log").read_text()
        assert "resumed from checkpoint step 5" in output

        # ...and the resume APPENDED (the first half is untouched
        # verbatim - a truncation would erase the loss history)
        full_lines = (run_b / "metrics.jsonl").read_text().strip().splitlines()
        assert len(full_lines) == TOTAL_STEPS
        assert full_lines[:HALF_STEPS] == mid_lines

        files = ["model_state_dict.pt", "optim_state_dict.pt",
                 "ema_state_dict.pt.0", "training_states.pt"]
        for name in files:
            a = torch.load(Path(run_a) / "dtensor_api" / str(TOTAL_STEPS) / name,
                           map_location="cpu", weights_only=False)
            b = torch.load(Path(run_b) / "dtensor_api" / str(TOTAL_STEPS) / name,
                           map_location="cpu", weights_only=False)
            if isinstance(a, dict) and "param_groups" in a:
                assert set(a["state"]) == set(b["state"]), name
                for pid in a["state"]:
                    for attr in a["state"][pid]:
                        assert torch.equal(a["state"][pid][attr],
                                           b["state"][pid][attr]), \
                            f"optimizer {name}[{pid}][{attr}] differs"
            elif isinstance(a, dict):
                assert set(a) == set(b), name
                for key in a:
                    if torch.is_tensor(a[key]):
                        assert torch.equal(a[key], b[key]), \
                            f"{name}[{key}] differs between the runs"
                    else:
                        assert a[key] == b[key], \
                            f"{name}[{key}] differs between the runs"
            else:
                assert a == b, name

        # the per-step losses of the resumed segment equal the
        # uninterrupted run's (metrics.jsonl is the human-readable
        # witness of the same identity)
        losses_a = _metrics(run_a)
        losses_b = {json.loads(l)["step"]: json.loads(l)["loss"]
                    for l in full_lines}
        assert sorted(losses_b) == list(range(1, TOTAL_STEPS + 1))
        for step in range(1, TOTAL_STEPS + 1):
            assert losses_a[step] == pytest.approx(
                losses_b[step], rel=1e-12), step
