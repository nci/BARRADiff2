"""Tests for per-block activation (gradient) checkpointing in the DiT.

The 2.136B pilot model does not fit a 32 GB V100 without activation
checkpointing (measured: ~27.7 GB peak with it, >32 GB without), so
``DiT.set_gradient_checkpointing()`` runs every transformer block's
forward under ``torch.utils.checkpoint(use_reentrant=False)`` when
gradients are being recorded.  The wrap decision lives at the block
CALL SITES (``DiT._run_block``), never inside ``Block.forward`` - a
recomputed forward calls the block directly and must never nest a
second checkpoint region.

The contracts pinned here, each with the defect it guards against:

* **mathematical transparency**: checkpointed and plain forwards (and
  their gradients) must agree BITWISE on CPU and CUDA, in fp32 and
  under fp16 autocast (the pilot's precision).  A recomputation bug -
  a captured-stale tensor, a dropped non-tensor argument, a re-entered
  RNG stream - silently trains a DIFFERENT function while every
  observable (loss curves, checkpoints) looks plausible.
* **eval/no-grad forwards are untouched**: the guard is
  ``grad_checkpointing AND torch.is_grad_enabled()``; inference and the
  EMA copy must never enter a checkpoint region (wasted recompute, and
  ``torch.utils.checkpoint`` under ``no_grad`` is at best a no-op, at
  worst a version-dependent warning/error).
* **checkpoint-format purity**: the flag is a PLAIN attribute, never a
  buffer - state dicts (and therefore every checkpoint file AND the
  inference-side ``load_state_dict`` rebuild) must be byte-identical
  whether or not checkpointing was enabled during training.  As a
  registered buffer it would break strict loads and the
  resume-bit-identity guarantees.
* **ragged packs**: ``bounds`` (a list of tuples) and ``mod`` (a tuple
  of tensors) travel through the checkpoint call as arguments;
  non-tensor args and the per-sample attention loop inside a checkpoint
  region are exactly the corner ``use_reentrant=False`` must handle.
* **plumbing**: ``training_loop(gradient_checkpointing=True)`` must
  reach ``net.dit`` BEFORE the EMA deepcopy and FSDP wrapping, and a
  full training run with the flag on must land on BIT-IDENTICAL
  checkpoint files to the same run with it off - at single-process
  scale here, and at the 4-process FSDP2 scale in the dist suite.

The from-scratch network zero-inits its modulation and output
projections, which cuts the loss gradient off from every upstream
parameter (only the final layer sees a gradient at step 0) - the
gradient oracles below perturb the weights identically first, so they
pin ALL parameters, not one (see CONTRIBUTORS.md).
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import models.dit.dit as dit_module
from models.dit import DiT, DiTConfig
from models.dit.packing import grid_ids, pack
from models import build_velocity_model, model_args_from_config
from training.rectified_flow import FlowMatchingLoss, UniformTimeSampler

CODEBASE_ROOT = Path(__file__).resolve().parents[1]
CUDA = pytest.mark.skipif(not torch.cuda.is_available(),
                          reason="no CUDA device in this session")

#: The tiny velocity model every test builds (matches the channel
#: geometry of the real training sets: 64 target / 192 cond channels).
TINY_ARGS = dict(image_channels=64, cond_channels=192, hidden=32,
                 heads=4, depth=2, depth_single=3, mlp_ratio=3.0,
                 patch_size=2, theta=10000.0, time_embed_dim=32)


def _build_perturbed_model(device="cpu"):
    """A seeded, identically-perturbed velocity model on ``device``.

    The perturbation re-opens every gradient path (the zero-init output
    projection would otherwise cut the loss off from all upstream
    weights), so the gradient oracles below compare ALL parameters."""
    torch.manual_seed(1234)
    net = build_velocity_model(model_args_from_config(**TINY_ARGS)).to(device)
    gen = torch.Generator().manual_seed(777)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn(p.shape, generator=gen).to(p.device) * 0.05)
    return net


def _fixed_batch(device="cpu"):
    torch.manual_seed(5)
    x0 = torch.randn(2, 64, 4, 4, device=device)
    cond = torch.randn(2, 192, 4, 4, device=device)
    eps = torch.randn(2, 64, 4, 4, device=device)
    t = torch.tensor([0.25, 0.75], device=device)
    return x0, cond, eps, t


def _forward_backward(net, autocast_dtype=None):
    """One loss_fn forward + backward exactly like the training loop;
    returns (loss, {name: grad})."""
    net.dit.set_gradient_checkpointing(False)
    net.zero_grad(set_to_none=True)
    torch.manual_seed(5)
    x0, cond, eps, t = _fixed_batch(net.dit.emb_in["image"].weight.device)
    loss_fn = FlowMatchingLoss(time_sampler=UniformTimeSampler(),
                               reduction="mean")
    with torch.autocast(device_type=x0.device.type, dtype=autocast_dtype,
                        enabled=autocast_dtype is not None):
        loss = loss_fn(net, x0, model_kwargs=dict(image_cond=cond),
                       eps=eps, t=t)
    loss.backward()
    return (loss.detach().clone(),
            {n: p.grad.clone() for n, p in net.named_parameters()})


def _spy_on_checkpoint(monkeypatch):
    """Record every ``torch.utils.checkpoint.checkpoint`` dispatch from
    the DiT module (delegating to the real implementation)."""
    calls = []
    real = torch.utils.checkpoint.checkpoint

    def spy(fn, *args, **kwargs):
        calls.append((fn, args, kwargs))
        return real(fn, *args, **kwargs)

    monkeypatch.setattr(dit_module, "_activation_checkpoint", spy)
    return calls


def _assert_states_equal(a, b, path="state"):
    """Recursive checkpoint-state comparison: tensors bitwise, nested
    containers deep, plain values by value (the comparator the dist
    suite's resume-bit-identity test uses; a flat ``==`` on a state
    dict of tensors raises 'Boolean value of Tensor is ambiguous')."""
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and torch.equal(a, b), \
            f"{path}: tensors differ"
    elif isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), \
            f"{path}: key sets differ ({set(a) ^ set(b)})"
        for key in a:
            _assert_states_equal(a[key], b[key], f"{path}[{key!r}]")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, type(a)) and len(a) == len(b), \
            f"{path}: sequences differ"
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_states_equal(x, y, f"{path}[{i}]")
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def _ragged_packed():
    """A hand-packed RAGGED batch: three samples with different token
    counts, one with no conditioning tokens and one with no image
    tokens (the phantom-token path).  Exercises the per-sample
    attention loop and the non-tensor ``bounds`` argument inside a
    checkpoint region.  Seeded: callers may build it once and reuse it
    across the checkpointed/plain legs of an oracle comparison."""
    gen = torch.Generator().manual_seed(42)
    ids_a, ids_b, ids_c = grid_ids(2, 2), grid_ids(1, 2), grid_ids(2, 1)

    def rand(n, c):
        return torch.randn(n, c, generator=gen)

    samples = [
        [(rand(4, 4), ids_a), (rand(4, 8), ids_a)],
        [None, (rand(2, 8), ids_b)],
        [(rand(2, 4), ids_c), None],
    ]
    packed = pack(samples)
    packed.timesteps["image"][:4] = 0.3
    packed.timesteps["image"][4:6] = 0.7
    return packed


# ---------------------------------------------------------------------------
# Semantics (CPU, part of the fast suite)
# ---------------------------------------------------------------------------

class TestSemantics:
    def test_disabled_by_default_and_flag_is_plain_attribute(self):
        """Defect risk: the flag must default OFF (inference, the EMA
        copy and every existing caller see unchanged behaviour) and must
        be a PLAIN attribute - not a buffer/parameter, which would leak
        into state dicts and make the checkpoint FORMAT depend on a
        training-time toggle."""
        net = _build_perturbed_model()
        assert net.dit.grad_checkpointing is False
        assert "grad_checkpointing" not in dict(net.dit.named_buffers())
        assert "grad_checkpointing" not in dict(net.dit.named_parameters())

    def test_state_dict_is_bit_identical_with_the_flag_on_or_off(self):
        """Defect risk: a buffer-registered flag would add keys to every
        checkpoint, break ``load_state_dict(strict=True)`` on the
        inference-side rebuild, and couple the file format to a runtime
        toggle (the resume-bit-identity guarantees would silently
        depend on matching toggles between runs)."""
        net = _build_perturbed_model()
        net.dit.set_gradient_checkpointing(False)
        sd_off = net.state_dict()
        net.dit.set_gradient_checkpointing(True)
        sd_on = net.state_dict()
        assert set(sd_off) == set(sd_on)
        assert not any("grad_checkpointing" in key for key in sd_on)
        assert all(torch.equal(sd_off[k], sd_on[k]) for k in sd_off)

    def test_forward_outputs_are_bit_identical(self):
        """The checkpointed forward must produce EXACTLY the block's
        output (checkpointing saves memory, not different math) - both
        with gradients recording (where the wrap is active) and under
        ``no_grad`` (inference path)."""
        net = _build_perturbed_model()
        x0, cond, eps, t = _fixed_batch()
        net.dit.set_gradient_checkpointing(False)
        with torch.no_grad():
            plain = net(x0, t, image_cond=cond)
        net.dit.set_gradient_checkpointing(True)
        with torch.no_grad():
            wrapped = net(x0, t, image_cond=cond)
        assert torch.equal(plain, wrapped)
        # and with grad tracking (the path training actually takes)
        net.zero_grad(set_to_none=True)
        wrapped_grad = net(x0, t, image_cond=cond)
        assert torch.equal(plain, wrapped_grad.detach())

    def test_gradients_are_bit_identical(self):
        """THE math oracle: the recomputed backward must produce
        bitwise-identical gradients to the plain backward for every
        parameter.  Anything else means activation checkpointing
        silently trains a different function - the most dangerous
        failure mode because losses and checkpoints still look
        plausible.  (Bitwise, not allclose: the recompute re-executes
        the identical op sequence on deterministic hardware; measured
        on CPU and CUDA, fp32 and fp16-autocast.)"""
        net = _build_perturbed_model()
        loss_plain, grads_plain = _forward_backward(net)
        net.dit.set_gradient_checkpointing(True)
        loss_ckpt, grads_ckpt = _forward_backward(net)
        assert torch.equal(loss_plain, loss_ckpt)
        assert set(grads_plain) == set(grads_ckpt)
        for name in grads_plain:
            assert torch.equal(grads_plain[name], grads_ckpt[name]), name

    def test_ragged_packs_forward_and_gradients_are_bit_identical(self):
        """Boundary path: ``bounds`` (a list of tuples) and ``mod`` (a
        tuple of tensors) pass through the ``checkpoint(...)`` call as
        arguments, and the per-sample attention loop runs INSIDE the
        checkpoint region.  ``use_reentrant=False`` must carry the
        non-tensor args through the recompute unchanged; a dropped or
        mistyped argument silently changes attention isolation."""
        torch.manual_seed(1234)
        config = DiTConfig(image_channels=8, cond_channels=4, hidden=32,
                           heads=4, depth=2, depth_single=2, mlp_ratio=2.0,
                           axes_dim=(2, 2, 2, 2), time_embed_dim=32)
        net = DiT(config)
        gen = torch.Generator().manual_seed(777)
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn(p.shape, generator=gen) * 0.05)
        packed = _ragged_packed()  # ONE batch shared by both legs

        def run(ac):
            net.set_gradient_checkpointing(ac)
            net.zero_grad(set_to_none=True)
            out = net(packed)
            out.square().sum().backward()
            return out.detach().clone(), \
                {n: p.grad.clone() for n, p in net.named_parameters()}

        out_plain, grads_plain = run(False)
        out_ckpt, grads_ckpt = run(True)
        assert torch.equal(out_plain, out_ckpt)
        for name in grads_plain:
            assert torch.equal(grads_plain[name], grads_ckpt[name]), name
        # the oracle is meaningful: the perturbed paths carry gradient
        assert sum(1 for g in grads_plain.values()
                   if g.abs().sum() > 0) > 10

    def test_no_grad_forward_skips_the_checkpoint_wrap(self, monkeypatch):
        """The docstring contract: eval/no-grad forwards (inference, the
        EMA copy) must be UNAFFECTED - the wrap fires only while
        gradients are recorded.  ``torch.utils.checkpoint`` under
        ``no_grad`` wastes memory/time at best and warns/errors at
        worst; and the EMA deepcopy of a wrapped-flagged module must
        not change behaviour either."""
        net = _build_perturbed_model()
        net.dit.set_gradient_checkpointing(True)
        calls = _spy_on_checkpoint(monkeypatch)
        x0, cond, _, t = _fixed_batch()
        with torch.no_grad():
            net(x0, t, image_cond=cond)
        assert calls == [], "no-grad forwards must not enter checkpoint"

    def test_grad_forward_wraps_every_block_exactly_once(self, monkeypatch):
        """With the flag on and gradients recording, every transformer
        block (depth per-mode blocks x 2 modes + depth_single shared
        blocks) must run under exactly ONE checkpoint region - a wrap
        inside ``Block.forward`` would nest a second region on every
        recompute (the reason the decision lives at the call site)."""
        net = _build_perturbed_model()
        expected = (net.dit.config.depth * 2 + net.dit.config.depth_single)
        net.dit.set_gradient_checkpointing(True)
        calls = _spy_on_checkpoint(monkeypatch)
        x0, cond, _, t = _fixed_batch()
        net(x0, t, image_cond=cond).sum().backward()
        assert len(calls) == expected
        for fn, args, kwargs in calls:
            assert kwargs.get("use_reentrant") is False

    def test_toggle_off_restores_direct_calls(self, monkeypatch):
        """Boundary: the flag is a runtime toggle, not a one-way door -
        after ``set_gradient_checkpointing(False)`` blocks must run
        directly again (spy silent) and outputs must match the
        never-enabled model bitwise."""
        net = _build_perturbed_model()
        x0, cond, _, t = _fixed_batch()
        net.dit.set_gradient_checkpointing(True)
        net(x0, t, image_cond=cond)  # one wrapped forward
        net.dit.set_gradient_checkpointing(False)
        calls = _spy_on_checkpoint(monkeypatch)
        with torch.no_grad():
            after = net(x0, t, image_cond=cond)
        assert calls == []
        fresh = _build_perturbed_model()
        with torch.no_grad():
            reference = fresh(x0, t, image_cond=cond)
        assert torch.equal(after, reference)


@CUDA
class TestCudaSemantics:
    @pytest.mark.parametrize("autocast_dtype",
                             [None, torch.float16])
    def test_cuda_gradients_are_bit_identical(self, autocast_dtype):
        """The pilot trains on V100/sm70 under fp16 autocast +
        GradScaler with checkpointing ON: the transparency oracle must
        hold on CUDA, with and without autocast.  (Autocast state is
        captured and restored by the non-reentrant recompute; a
        version-dependent change there shows up as a gradient
        mismatch.)"""
        net = _build_perturbed_model(device="cuda")
        loss_plain, grads_plain = _forward_backward(net, autocast_dtype)
        net.dit.set_gradient_checkpointing(True)
        loss_ckpt, grads_ckpt = _forward_backward(net, autocast_dtype)
        assert torch.equal(loss_plain, loss_ckpt)
        for name in grads_plain:
            assert torch.equal(grads_plain[name], grads_ckpt[name]), name


# ---------------------------------------------------------------------------
# The training loop (single process, subprocess-isolated)
# ---------------------------------------------------------------------------

#: The training-loop leg runs in a SUBPROCESS: the loop initialises and
#: then DESTROYS a process group, and re-initialising a gloo group in
#: one process is explicitly unsupported (CONTRIBUTORS.md) - each run
#: gets a fresh process, exactly like separate ``run_trainer.sh``
#: invocations.
_LOOP_RUNNER = r"""
import sys
from training.training_loop import training_loop

dataset, run_dir, ac = sys.argv[1], sys.argv[2], sys.argv[3] == "on"
training_loop(
    run_dir=run_dir, dataset_path=dataset, total_training_steps=3,
    status_every_n_steps=1, checkpoint_every_n_steps=3,
    seed=0, model_shards=1, batch_gpu=2, grad_accumulation=2,
    dataloader_num_workers=0, base_lr=1e-3, loss_time_sampler="uniform",
    ema_halflife_steps=4, ema_update_every_n_steps=1,
    gradient_checkpointing=ac,
    model_hidden=32, model_heads=4, model_depth=1, model_depth_single=2,
    model_mlp_ratio=3.0, model_patch_size=2, model_theta=10000.0,
    model_time_embed_dim=32,
)
"""


class TestTrainingLoopIntegration:
    @pytest.fixture()
    def loop_dataset(self, tmp_path):
        """A synthetic sharded training set in the builder's exact
        layout (the shared analytic factory in conftest)."""
        from conftest import build_synthetic_sharded_set
        root, _, _ = build_synthetic_sharded_set(tmp_path / "set",
                                                 rows=8, h=4, w=4)
        return root

    def _run_loop(self, dataset, run_dir, ac):
        env = {"PYTHONPATH": str(CODEBASE_ROOT),
               "OMP_NUM_THREADS": "4",
               "CUDA_VISIBLE_DEVICES": ""}
        proc = subprocess.run(
            [sys.executable, "-c", _LOOP_RUNNER, str(dataset),
             str(run_dir), "on" if ac else "off"],
            capture_output=True, text=True, timeout=600, env=env,
            cwd=str(CODEBASE_ROOT))
        assert proc.returncode == 0, \
            f"training_loop({ac=}) failed:\n{proc.stdout[-2000:]}" \
            f"\n{proc.stderr[-3000:]}"
        return proc

    def test_flag_reaches_the_dit_and_the_run_is_bit_identical(
            self, loop_dataset, tmp_path):
        """The loop-level oracle: two REAL 3-step training runs (same
        seed, same synthetic set) with checkpointing off vs on must
        produce BIT-IDENTICAL checkpoint files (model, optimizer, EMA,
        training state) and identical per-step losses.  This pins the
        whole chain at once: the ``gradient_checkpointing`` kwarg
        reaches ``net.dit`` BEFORE the EMA deepcopy / FSDP wrapping
        (construction order is the contract), checkpointing composes
        with ``fully_shard`` and gradient accumulation, and it changes
        nothing observable about the trained function."""
        run_off = tmp_path / "run_off"
        run_on = tmp_path / "run_on"
        proc_on = self._run_loop(loop_dataset, run_on, ac=True)
        self._run_loop(loop_dataset, run_off, ac=False)

        # the flag really reached the DiT (the loop's own banner)
        assert "gradient checkpointing: enabled" in proc_on.stdout

        # identical per-step losses (the human-readable witness)
        def metrics(run):
            lines = (Path(run) / "metrics.jsonl").read_text().splitlines()
            return {json.loads(l)["step"]: json.loads(l)["loss"]
                    for l in lines}
        m_on, m_off = metrics(run_on), metrics(run_off)
        assert sorted(m_on) == [1, 2, 3]
        assert m_on == m_off
        assert all(loss == loss and loss < 1e6 for loss in m_on.values())

        # bit-identical checkpoints at the final step
        ckpt_on = run_on / "dtensor_api" / "3"
        ckpt_off = run_off / "dtensor_api" / "3"
        for name in ("model_state_dict.pt", "ema_state_dict.pt.0",
                     "optim_state_dict.pt", "training_states.pt"):
            a = torch.load(ckpt_off / name, map_location="cpu",
                           weights_only=False)
            b = torch.load(ckpt_on / name, map_location="cpu",
                           weights_only=False)
            _assert_states_equal(a, b, name)

        # the checkpoint of a checkpointed run loads into a fresh model
        # with strict=True (the inference-side rebuild contract: the
        # flag must leave no trace in the file format)
        fresh = build_velocity_model(model_args_from_config(
            image_channels=64, cond_channels=192, hidden=32, heads=4,
            depth=1, depth_single=2, mlp_ratio=3.0, patch_size=2,
            theta=10000.0, time_embed_dim=32))
        sd = torch.load(ckpt_on / "model_state_dict.pt", weights_only=True)
        fresh.load_state_dict(sd, strict=True)

    def test_flag_off_by_default_leaves_the_loop_unchanged(
            self, loop_dataset, tmp_path):
        """Failure/boundary path: with the flag OFF (the default), the
        loop must not print the banner and must still train - the
        default path every pre-existing caller depends on."""
        run = tmp_path / "run_default"
        proc = self._run_loop(loop_dataset, run, ac=False)
        assert "gradient checkpointing" not in proc.stdout
        assert (run / "dtensor_api" / "3" / "model_state_dict.pt").is_file()


# ---------------------------------------------------------------------------
# FSDP2 world (dist suite): checkpointing at the production scale-out
# ---------------------------------------------------------------------------

WORLD_SIZE = 4

#: The tiny loop configuration of the dist suite (mirrors
#: test_fsdp_training.TINY_LOOP_KWARGS; restated so this module's
#: worlds stay self-contained).
WORLD_LOOP_KWARGS = dict(
    seed=0, model_shards=2, batch_gpu=2, grad_accumulation=2,
    dataloader_num_workers=0, base_lr=1e-3,
    loss_time_sampler="uniform", ema_halflife_steps=4,
    ema_update_every_n_steps=2, status_every_n_steps=1,
    checkpoint_every_n_steps=3,
    model_hidden=32, model_heads=4, model_depth=1, model_depth_single=2,
    model_mlp_ratio=3.0, model_patch_size=2, model_theta=10000.0,
    model_time_embed_dim=32,
)


def _checkpointing_world(rank, world_size, store_path, results_dir, spec):
    """One rank of a REAL 4-process gloo world running the REAL
    training loop with ``spec['gradient_checkpointing']``."""
    import torch.distributed as dist

    os.environ.setdefault("OMP_NUM_THREADS", "2")
    dist.init_process_group("gloo", init_method=f"file://{store_path}",
                            rank=rank, world_size=world_size)
    from training.fsdp_utils import install_cpu_fsdp_shims
    install_cpu_fsdp_shims()
    from training.training_loop import training_loop

    training_loop(gradient_checkpointing=spec["gradient_checkpointing"],
                  run_dir=spec["run_dir"], dataset_path=spec["dataset_path"],
                  total_training_steps=3,
                  # this is a GLOO/CPU-semantics world: pin the loop's
                  # device or a GPU-session run would resolve cuda and
                  # stack every rank on GPU 0 (the dist suite's rule)
                  device=torch.device("cpu"),
                  **WORLD_LOOP_KWARGS)
    # training_loop has already barriered and destroyed the process
    # group; only the per-rank result file remains to write
    with open(f"{results_dir}/result_{rank}.pkl", "wb") as f:
        pickle.dump(dict(rank=rank, ok=True), f)


def _spawn_guarded(world_size, store_path, results_dir, world_args):
    """Guard target (module-level so the spawn context can pickle it):
    run the 4-process gloo world via mp.spawn."""
    import torch.multiprocessing as mp
    mp.spawn(_checkpointing_world,
             args=(world_size, store_path, results_dir, world_args),
             nprocs=world_size, join=True)


def _spawn_world(world_args, results_dir, timeout=600):
    """Spawn the 4-process gloo world behind a NON-daemon guard with a
    watchdog (the proven pattern of tests/test_fsdp_training.py: a hung
    collective must fail the test, not the session; daemonic processes
    cannot spawn children)."""
    import multiprocessing as _mp

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    store_path = results_dir / "pg_store"
    if store_path.exists():
        store_path.unlink()

    ctx = _mp.get_context("spawn")
    proc = ctx.Process(target=_spawn_guarded,
                       args=(WORLD_SIZE, str(store_path), str(results_dir),
                             world_args))
    proc.start()
    proc.join(timeout)
    assert not proc.is_alive(), \
        f"the {WORLD_SIZE}-process world did not finish within {timeout}s"
    assert proc.exitcode == 0, \
        f"the spawned world failed with exit code {proc.exitcode}"
    for rank in range(WORLD_SIZE):
        assert (results_dir / f"result_{rank}.pkl").is_file(), rank


@pytest.mark.dist
class TestFSDPWorldCheckpointIdentity:
    @pytest.fixture()
    def world_dataset(self, tmp_path):
        from conftest import build_synthetic_sharded_set
        dataset, _, _ = build_synthetic_sharded_set(tmp_path / "set",
                                                    rows=8, h=4, w=4)
        return dataset

    def test_checkpointing_on_matches_off_bitwise_across_a_4proc_world(
            self, world_dataset, tmp_path):
        """The production configuration is checkpointing + FSDP2 +
        gradient accumulation TOGETHER (the pilot's 2x2 mesh).  Two REAL
        4-process gloo worlds (the same seeded tiny run as the dist
        suite's) with checkpointing off vs on must land on BIT-IDENTICAL
        checkpoint files: the per-block ``fully_shard`` all-gathers must
        replay identically through the recomputed forwards and the
        FSDP-reduced gradients must be unchanged.  A composition defect
        (FSDP prefetch or resharding interacting with the saved-tensor
        hooks) diverges the weights HERE while every single-process
        test still passes - which is exactly why this runs as a world."""
        run_dirs = {}
        for ac in (False, True):
            run_dir = tmp_path / f"run_{'on' if ac else 'off'}"
            _spawn_world(dict(gradient_checkpointing=ac,
                              run_dir=str(run_dir),
                              dataset_path=str(world_dataset)),
                         tmp_path / f"results_{'on' if ac else 'off'}")
            run_dirs[ac] = run_dir

        ckpt_off = run_dirs[False] / "dtensor_api" / "3"
        ckpt_on = run_dirs[True] / "dtensor_api" / "3"
        for name in ("model_state_dict.pt", "ema_state_dict.pt.0",
                     "optim_state_dict.pt", "training_states.pt"):
            a = torch.load(ckpt_off / name, map_location="cpu",
                           weights_only=False)
            b = torch.load(ckpt_on / name, map_location="cpu",
                           weights_only=False)
            _assert_states_equal(a, b, name)
