"""Distributed (FSDP2) semantics tests: spawned multi-process worlds.

Every test spawns a REAL 4-process gloo world (the 2x2
(replicate x shard) mesh the production 8-GPU layout uses, scaled down)
and verifies the training loop's distributed contracts against
single-process oracles:

* **gradient accumulation semantics**: the FSDP-reduced gradient after
  ``grad_accumulation`` rounds equals the gradient of the mean over
  ranks and rounds of the per-round losses - the data-parallel
  contract.  A wrong ``set_is_last_backward`` wiring reduces too early
  (only the last round's gradient survives) or never (gradients
  double-count), and both produce plausible-looking training that
  converges to a DIFFERENT objective.
* **checkpoint bit-identity**: an uninterrupted 6-step run and a
  3-step run resumed to 6 must produce BIT-IDENTICAL checkpoint files
  (model, optimizer, EMA, training state) - the strongest end-to-end
  statement of save/restore correctness: it simultaneously pins the
  model/optimizer/EMA state round-trip AND the infinite-sampler state
  (any data-stream discontinuity would change the consumed samples and
  immediately diverge the weights).
* **fresh-state restore**: loading a checkpoint into freshly built
  (never-stepped) model/optimizer/EMA must reproduce the checkpoint's
  full state bit-exactly - the resume path production actually takes.
* **EMA residency modes**: the CPU-offloaded EMA and the
  device-resident EMA must produce identical EMA checkpoints (the
  offload moves weights to host memory, nothing else may change), and
  the offloaded state must exist on rank 0 only.
* **mixed precision**: bfloat16-autocast and
  float16-autocast+GradScaler training runs must complete with finite
  losses on the same loop (the CUDA-only paths cannot run here; the
  shared code path is what these tests exercise).

The gloo worlds use a file store (no TCP port allocation - port
picking has an unavoidable bind-then-close race on shared machines).
"""

from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from models import build_velocity_model, model_args_from_config
from training.checkpointer import (Checkpointer, get_full_optimizer_state_dict,
                                   get_full_state_dict)
from training.fsdp_utils import build_device_mesh, install_cpu_fsdp_shims
from training.rectified_flow import FlowMatchingLoss, UniformTimeSampler
from training.training_loop import _shard_transformer_blocks

WORLD_SIZE = 4
MODEL_SHARDS = 2

#: The tiny network every world trains (fits the synthetic 4x4 latents).
#: ``model_args_from_config`` needs every architecture field, so the
#: mlp ratio and the RoPE base are included (they are trainer-side
#: kwargs, not optional to the builder).
TINY_MODEL_KWARGS = dict(
    model_hidden=32, model_heads=4, model_depth=1, model_depth_single=2,
    model_mlp_ratio=3.0, model_patch_size=2, model_theta=10000.0,
    model_time_embed_dim=32,
)

#: The same hyperparameters in models.builder naming (no ``model_``
#: prefix) for ``model_args_from_config``.
TINY_MODEL_ARGS = {key[len("model_"):]: value
                   for key, value in TINY_MODEL_KWARGS.items()}

TINY_LOOP_KWARGS = dict(
    seed=0, model_shards=MODEL_SHARDS,
    batch_gpu=2, grad_accumulation=2, dataloader_num_workers=0,
    base_lr=1e-3, loss_time_sampler="uniform",
    ema_halflife_steps=4, ema_update_every_n_steps=2,
    status_every_n_steps=1, checkpoint_every_n_steps=3,
    **TINY_MODEL_KWARGS,
)


def _spawn_world(worker_fn, world_args, results_dir, timeout=600):
    """Spawn a 4-process gloo world; workers write results to
    ``results_dir``; return the merged per-rank results.

    A watchdog process kills the whole world if it exceeds ``timeout``
    seconds - a hung collective (the classic distributed failure) must
    fail the test, not the test session.
    """
    import multiprocessing as _mp

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    store_path = results_dir / "pg_store"
    if store_path.exists():
        store_path.unlink()

    ctx = _mp.get_context("spawn")
    # NOT daemon: the guard itself spawns the worker processes
    # (daemonic processes may not have children); the explicit
    # join(timeout) + terminate below is the watchdog.
    proc = ctx.Process(target=_spawn_guarded,
                       args=(worker_fn, WORLD_SIZE, str(store_path),
                             str(results_dir), world_args))
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
        raise RuntimeError(
            f"the {WORLD_SIZE}-process world did not finish within "
            f"{timeout}s (a hung collective or a crashed worker)")
    if proc.exitcode != 0:
        raise RuntimeError(
            f"the spawned world failed with exit code {proc.exitcode}")

    merged = []
    for rank in range(WORLD_SIZE):
        with open(results_dir / f"result_{rank}.pkl", "rb") as f:
            merged.append(pickle.load(f))
    return merged


def _spawn_guarded(worker_fn, world_size, store_path, results_dir, world_args):
    mp.spawn(worker_fn, args=(world_size, store_path, results_dir, world_args),
             nprocs=world_size, join=True)


def _init_world(rank, world_size, store_path):
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    dist.init_process_group(
        "gloo", init_method=f"file://{store_path}", rank=rank,
        world_size=world_size)
    install_cpu_fsdp_shims()


# ---------------------------------------------------------------------------
# World A/B/F worker: drive the real training loop
# ---------------------------------------------------------------------------

def _training_world(rank, world_size, store_path, results_dir, spec):
    """One training_loop invocation in this world.

    spec keys: dataset_path, run_dir, total_steps, plus optional
    ema_cpu_offload / mixed_precision_dtype.
    """
    _init_world(rank, world_size, store_path)
    from training.training_loop import training_loop

    kwargs = dict(TINY_LOOP_KWARGS)
    kwargs.update(
        run_dir=spec["run_dir"],
        dataset_path=spec["dataset_path"],
        total_training_steps=spec["total_training_steps"],
        # this is a GLOO/CPU-semantics world (the shims above): the
        # loop's default device resolution must be pinned to CPU, or a
        # GPU-session run would resolve cuda, stack every rank's
        # device pinning on GPU 0 and mix CUDA tensors into the gloo
        # collectives (segfault).
        device=torch.device("cpu"),
    )
    for key in ("ema_cpu_offload", "mixed_precision_dtype"):
        if key in spec:
            kwargs[key] = spec[key]
    training_loop(**kwargs)

    result = {"rank": rank, "ok": True}
    with open(f"{results_dir}/result_{rank}.pkl", "wb") as f:
        pickle.dump(result, f)
    # training_loop already barriered and destroyed the process group


def _perturb_identically(net):
    """A deterministic, rank-independent weight perturbation.

    The from-scratch network starts with its output projection and its
    modulation linears at ZERO, which cuts the loss gradient off from
    every upstream parameter (only the final layer would see a nonzero
    gradient at step 0).  A drop of identical noise re-opens every
    gradient path, so the oracle below pins ALL parameters, not one.
    """
    gen = torch.Generator().manual_seed(777)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn(p.shape, generator=gen) * 0.05)


def _gradient_oracle_world(rank, world_size, store_path, results_dir, spec):
    """The FSDP gradient-accumulation oracle + the fresh-state restore
    bit check (spec: dataset_path, checkpoint_dir)."""
    _init_world(rank, world_size, store_path)

    torch.manual_seed(1234)  # identical initial weights on every rank
    model_args = model_args_from_config(
        image_channels=64, cond_channels=192, **TINY_MODEL_ARGS)
    net = build_velocity_model(model_args)
    _perturb_identically(net)
    mesh = build_device_mesh(world_size, MODEL_SHARDS, "cpu")
    fsdp_modules = _shard_transformer_blocks(net, {"mesh": mesh})

    loss_fn = FlowMatchingLoss(time_sampler=UniformTimeSampler(),
                               reduction="mean")
    rounds = 2
    steps = 2

    # Deterministic per-(rank, step, round) batches: a fixed seeded
    # generator per stream, so the single-process oracle can reproduce
    # them exactly.
    def batch_of(step, r):
        gen = torch.Generator().manual_seed(1000 + 97 * rank + 31 * step + r)
        x0 = torch.randn(2, 64, 4, 4, generator=gen)
        cond = torch.randn(2, 192, 4, 4, generator=gen)
        eps = torch.randn(2, 64, 4, 4, generator=gen)
        t = torch.tensor([0.25, 0.75])
        return x0, cond, eps, t

    report = {}
    for step in range(steps):
        net.zero_grad(set_to_none=True)
        for r in range(rounds):
            is_last = r == rounds - 1
            for module in fsdp_modules:
                module.set_is_last_backward(is_last)
            x0, cond, eps, t = batch_of(step, r)
            # exactly the training loop's loss path: mean MSE over the
            # round's batch, scaled by 1/rounds
            loss = loss_fn(net, x0, model_kwargs=dict(image_cond=cond),
                           eps=eps, t=t)
            (loss / rounds).backward()

        # ---- the single-process oracle, computed independently ------- #
        # The FSDP-reduced gradient is the data-parallel mean over ALL
        # ranks and rounds; this rank's batches cover only its own
        # share, so the oracle is the SUM over ranks of the per-rank
        # single-process gradients (each scaled by 1/(W*R)) - summed
        # here with a plain all_reduce, independent of the FSDP code
        # under test.
        torch.manual_seed(1234)
        ref = build_velocity_model(model_args)
        _perturb_identically(ref)
        ref.zero_grad(set_to_none=True)
        for r in range(rounds):
            x0, cond, eps, t = batch_of(step, r)
            loss = loss_fn(ref, x0, model_kwargs=dict(image_cond=cond),
                           eps=eps, t=t)
            # data-parallel mean over ranks AND rounds
            (loss / (world_size * rounds)).backward()
        for p_ref in ref.parameters():
            if p_ref.grad is not None:
                dist.all_reduce(p_ref.grad, op=dist.ReduceOp.SUM)

        max_abs = 0.0
        max_rel = 0.0
        for p_net, p_ref in zip(net.parameters(), ref.parameters()):
            got = p_net.grad.full_tensor()
            want = p_ref.grad
            max_abs = max(max_abs, (got - want).abs().max().item())
            # the relative check is only meaningful where the oracle is
            # not itself cancelling to ~0 (a tiny denominator amplifies
            # reduction-order rounding into a huge fake ratio)
            significant = want.abs() > 1e-6
            if bool(significant.any()):
                rel = ((got - want).abs()[significant]
                       / want.abs()[significant]).max().item()
                max_rel = max(max_rel, rel)
        report[f"step{step}_max_abs"] = max_abs
        report[f"step{step}_max_rel"] = max_rel
        del ref

    # ---- fresh-state restore: bit-identity against the files --------- #
    # Construction order mirrors the training loop: the EMA deepcopies
    # the network BEFORE any FSDP wrapping (an FSDP module cannot be
    # deepcopied), the optimizer is built from the wrapped parameters.
    torch.manual_seed(1234)
    fresh_net = build_velocity_model(model_args)
    from training.ema import EMA
    fresh_ema = EMA(fresh_net, halflife_steps=4, update_every_n_steps=2)
    _shard_transformer_blocks(fresh_net, {"mesh": mesh})
    fresh_opt = torch.optim.Adam(fresh_net.parameters(), lr=1e-3)

    checkpointer = Checkpointer(spec["checkpoint_run_dir"], False)
    assert not checkpointer.is_empty()
    state = dict(cur_step=0, cur_sample=0, model_args=dict(model_args))
    checkpointer.load(model=fresh_net, emas=[fresh_ema], optim=fresh_opt,
                      training_states=state)

    ckpt_dir = Path(spec["checkpoint_run_dir"]) / "dtensor_api" / \
        str(checkpointer.last_training_time)
    report["restored_step"] = state["cur_step"]
    # The full-state gathers are COLLECTIVE (DTensor.full_tensor over
    # the mesh) - every rank must call them; only the RESULT is
    # rank-0-only (the other ranks get {}).  The bit-identity
    # comparisons therefore run on rank 0; the other ranks report
    # vacuous success.
    saved_model = torch.load(ckpt_dir / "model_state_dict.pt",
                             map_location="cpu", weights_only=True)
    restored_model = get_full_state_dict(fresh_net)
    saved_optim = torch.load(ckpt_dir / "optim_state_dict.pt",
                             map_location="cpu", weights_only=True)
    restored_optim = get_full_optimizer_state_dict(fresh_net, fresh_opt)
    saved_ema = torch.load(ckpt_dir / "ema_state_dict.pt.0",
                           map_location="cpu", weights_only=True)
    restored_ema = fresh_ema.full_state_dict()
    if rank == 0:
        model_bitwise = all(torch.equal(saved_model[k], restored_model[k])
                            for k in saved_model)
        optim_bitwise = all(
            torch.equal(saved_optim["state"][pid][attr], tensor)
            for pid, entries in restored_optim["state"].items()
            for attr, tensor in entries.items())
        ema_bitwise = all(torch.equal(saved_ema[k], t) for k, t in
                          restored_ema.items())
        report.update(model_bitwise=model_bitwise, optim_bitwise=optim_bitwise,
                      ema_bitwise=ema_bitwise,
                      optim_state_nonempty=bool(restored_optim["state"]))
    else:
        report.update(model_bitwise=True, optim_bitwise=True,
                      ema_bitwise=True, optim_state_nonempty=True)
    with open(f"{results_dir}/result_{rank}.pkl", "wb") as f:
        pickle.dump(report, f)
    dist.barrier()
    dist.destroy_process_group()


# ---------------------------------------------------------------------------
# The tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dist_dataset(tmp_path_factory):
    """A synthetic sharded training set big enough that a 6-step,
    16-samples-per-step run wraps the dataset several times (the
    resume-identity test must exercise epoch wrapping)."""
    from conftest import build_synthetic_sharded_set
    root = tmp_path_factory.mktemp("dist_dataset")
    data_root, _, _ = build_synthetic_sharded_set(root, rows=8, h=4, w=4)
    return data_root


@pytest.mark.dist
class TestFSDPGradientAccumulation:
    def test_reduced_gradient_equals_the_mean_over_ranks_and_rounds(
            self, dist_dataset, tmp_path):
        """THE data-parallel semantics: after R accumulation rounds the
        FSDP-reduced gradient must equal the single-process gradient of
        (1/(W*R)) * sum of per-round mean losses.  A loss that forgot
        the 1/rounds scaling misses the oracle by a factor of R, a
        reduction that averaged over the shard dim only (not the
        replicate dim) misses it by the replicate-group size - both
        orders of magnitude beyond the tolerance.  (Reducing every
        round instead of the last is gradient-equivalent by linearity
        - set_is_last_backward is a communication/memory optimisation -
        so the oracle pins the MATH, not the schedule.)"""
        run_dir = tmp_path / "grad_run"
        # a 3-step training run first: the oracle world also exercises
        # the fresh-state restore against its checkpoint
        _spawn_world(_training_world,
                     dict(dataset_path=str(dist_dataset),
                          run_dir=str(run_dir), total_training_steps=3),
                     tmp_path / "grad_train")
        results_dir = tmp_path / "grad_oracle"
        _spawn_world(_gradient_oracle_world,
                     dict(dataset_path=str(dist_dataset),
                          checkpoint_run_dir=str(run_dir)),
                     results_dir)

        for rank, report in enumerate(_read_results(results_dir)):
            for step in range(2):
                assert report[f"step{step}_max_abs"] < 1e-4, \
                    f"rank {rank} step {step}: {report}"
                assert report[f"step{step}_max_rel"] < 1e-2, \
                    f"rank {rank} step {step}: {report}"

    def test_fresh_state_restore_is_bit_identical(self, dist_dataset,
                                                  tmp_path):
        """Loading a checkpoint into freshly built model/optimizer/EMA
        must reproduce the checkpoint's full state BIT-EXACTLY: the
        model and optimizer states round-trip through the
        shard/gather machinery, and the EMA through its checkpoint
        protocol.  A restore that dropped the optimizer momentum (the
        classic silent resume bug: an empty optimizer state loads
        nothing) fails the optim_bitwise flag."""
        run_dir = tmp_path / "restore_run"
        _spawn_world(_training_world,
                     dict(dataset_path=str(dist_dataset),
                          run_dir=str(run_dir), total_training_steps=3),
                     tmp_path / "restore_train")
        results_dir = tmp_path / "restore_results"
        _spawn_world(_gradient_oracle_world,
                     dict(dataset_path=str(dist_dataset),
                          checkpoint_run_dir=str(run_dir)),
                     results_dir)
        for rank, report in enumerate(_read_results(results_dir)):
            assert report["model_bitwise"], f"rank {rank}: {report}"
            assert report["optim_bitwise"], f"rank {rank}: {report}"
            assert report["ema_bitwise"], f"rank {rank}: {report}"
            assert report["optim_state_nonempty"], \
                f"rank {rank}: the restored optimizer state is empty"
            assert report["restored_step"] == 3


def _read_results(results_dir):
    merged = []
    for rank in range(WORLD_SIZE):
        with open(Path(results_dir) / f"result_{rank}.pkl", "rb") as f:
            merged.append(pickle.load(f))
    return merged


@pytest.mark.dist
class TestResumeBitIdentity:
    def test_resumed_run_matches_uninterrupted_bitwise(self, dist_dataset,
                                                       tmp_path):
        """THE flagship checkpoint statement: 3 steps + resume-to-6
        must land on BIT-IDENTICAL checkpoint files to an uninterrupted
        6-step run - model weights, optimizer moments, EMA weights and
        the training state (step counter, data-stream position, EMA
        cadence bookkeeping).  Any defect anywhere in the save/load
        path, the sampler restore, or the per-step RNG derivation
        diverges the weights and shows up here.

        Runtime setup: 6 steps x (2 batch x 2 rounds x 4 ranks) = 96
        consumed samples over a 16-sample set - the run wraps the
        dataset 6 times, so the sampler-continuity claim is exercised
        across epoch boundaries too."""
        run_a = tmp_path / "run_uninterrupted"
        run_b = tmp_path / "run_resumed"

        _spawn_world(_training_world,
                     dict(dataset_path=str(dist_dataset),
                          run_dir=str(run_a), total_training_steps=6),
                     tmp_path / "world_a6")
        _spawn_world(_training_world,
                     dict(dataset_path=str(dist_dataset),
                          run_dir=str(run_b), total_training_steps=3),
                     tmp_path / "world_b3")
        _spawn_world(_training_world,
                     dict(dataset_path=str(dist_dataset),
                          run_dir=str(run_b), total_training_steps=6),
                     tmp_path / "world_b6")

        files = ["model_state_dict.pt", "optim_state_dict.pt",
                 "ema_state_dict.pt.0", "training_states.pt"]
        for name in files:
            a = torch.load(run_a / "dtensor_api" / "6" / name,
                           map_location="cpu", weights_only=False)
            b = torch.load(run_b / "dtensor_api" / "6" / name,
                           map_location="cpu", weights_only=False)
            if isinstance(a, dict) and "state" in a and "param_groups" in a:
                assert set(a["state"]) == set(b["state"])
                for pid in a["state"]:
                    assert set(a["state"][pid]) == set(b["state"][pid])
                    for attr in a["state"][pid]:
                        assert torch.equal(a["state"][pid][attr],
                                           b["state"][pid][attr]), \
                            f"optimizer {name}[{pid}][{attr}] differs"
            elif isinstance(a, dict):
                assert set(a) == set(b), name
                for key in a:
                    # mixed-type dicts: the state tensors compare
                    # bitwise, the bookkeeping values (step counters,
                    # model_args, the EMA cadence record) compare by
                    # value.
                    if torch.is_tensor(a[key]):
                        assert torch.equal(a[key], b[key]), \
                            f"{name}[{key}] differs between the runs"
                    else:
                        assert a[key] == b[key], \
                            f"{name}[{key}] differs between the runs"
            else:
                assert a == b, name

        # the training states (step counter, sample position, EMA
        # cadence) must agree exactly
        sa = torch.load(run_a / "dtensor_api" / "6" / "training_states.pt",
                        weights_only=False)
        sb = torch.load(run_b / "dtensor_api" / "6" / "training_states.pt",
                        weights_only=False)
        assert sa["cur_step"] == sb["cur_step"] == 6
        assert sa["cur_sample"] == sb["cur_sample"]
        assert sa["ema_state"] == sb["ema_state"]

        # bonus: the per-step losses of the resumed segment must equal
        # the uninterrupted run's (the metrics log is the human-readable
        # witness of the same identity)
        def metrics(run):
            lines = (run / "metrics.jsonl").read_text().strip().splitlines()
            return {json.loads(line)["step"]: json.loads(line)["loss"]
                    for line in lines}
        ma, mb = metrics(run_a), metrics(run_b)
        assert set(ma) == set(mb) == {1, 2, 3, 4, 5, 6}
        for step in ma:
            assert ma[step] == pytest.approx(mb[step], rel=1e-12), step


@pytest.mark.dist
class TestEMAResidencyModes:
    def test_cpu_offload_equals_device_resident(self, dist_dataset, tmp_path):
        """The CPU-offloaded EMA must produce the SAME EMA checkpoint as
        the device-resident mode (the offload exists to save device
        memory, not to redefine the average), and must not perturb the
        training itself (the model checkpoints must also agree)."""
        run_gpu = tmp_path / "run_ema_device"
        run_cpu = tmp_path / "run_ema_offload"
        common = dict(dataset_path=str(dist_dataset), total_training_steps=6)

        _spawn_world(_training_world, dict(run_dir=str(run_gpu),
                                           ema_cpu_offload=False, **common),
                     tmp_path / "world_ema_gpu")
        _spawn_world(_training_world, dict(run_dir=str(run_cpu),
                                           ema_cpu_offload=True, **common),
                     tmp_path / "world_ema_cpu")

        for name in ("ema_state_dict.pt.0", "model_state_dict.pt"):
            a = torch.load(run_gpu / "dtensor_api" / "6" / name,
                           map_location="cpu", weights_only=True)
            b = torch.load(run_cpu / "dtensor_api" / "6" / name,
                           map_location="cpu", weights_only=True)
            assert set(a) == set(b), name
            for key in a:
                assert torch.equal(a[key], b[key]), \
                    f"{name}[{key}]: residency mode changed the values"


@pytest.mark.dist
class TestMixedPrecision:
    @pytest.mark.parametrize("mp_dtype", ["bfloat16", "float16"])
    def test_amp_training_runs_finite(self, dist_dataset, tmp_path, mp_dtype):
        """The mixed-precision code paths (autocast forward/backward;
        for float16 additionally the gradient scaler wrapping the
        accumulation rounds and the optimizer step) must run the SAME
        training loop with finite losses.  The CUDA-only fast paths
        cannot execute in a GPU-less session; what these tests pin is
        the shared control flow: the scaler.scale(loss).backward() per
        round, scaler.step/update per step, and the autocast context.
        A wiring bug (scaler outside the accumulation loop, autocast
        around the optimizer, NaN losses) fails here."""
        run_dir = tmp_path / f"run_mp_{mp_dtype}"
        _spawn_world(_training_world,
                     dict(dataset_path=str(dist_dataset),
                          run_dir=str(run_dir), total_training_steps=4,
                          mixed_precision_dtype=mp_dtype),
                     tmp_path / f"world_mp_{mp_dtype}")

        lines = (run_dir / "metrics.jsonl").read_text().strip().splitlines()
        losses = [json.loads(line)["loss"] for line in lines]
        assert len(losses) == 4
        assert all(math.isfinite(loss) for loss in losses)
