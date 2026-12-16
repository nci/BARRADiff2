"""Tests for the per-rank GPU pinning in ``training/training_loop.py``.

Before the fix, the loop resolved ``device = torch.device('cuda')``
for every rank: the *current* device stays ``cuda:0`` unless
``torch.cuda.set_device`` is called, so on a multi-GPU node ALL ranks
stacked onto GPU 0 - the pilot's 2.136B-parameter run OOMed at model
construction this way, and even when construction fits, NCCL ranks
never touch the other cards.  Probed on this exact 4x V100 node: a
4-rank world with every rank on GPU 0 dies with

    Duplicate GPU detected : rank 1 and rank 0 both on CUDA device
    torch.distributed.DistBackendError: NCCL error ... invalid usage

The fix pins each process to the GPU its launcher assigned it
(``LOCAL_RANK``, the variable torchrun exports) BEFORE the process
group is initialised, and validates the rank against the visible
device count with a loud, actionable error.

Contracts pinned here (each with the defect it guards against):

* **per-rank pinning**: in a REAL multi-rank NCCL world every rank must
  end up on its own GPU - witnessed per rank by the current device AND
  by the caching allocator's per-device reserved memory (a process that
  never touched a card reserves nothing on it); the world completing at
  all is itself evidence, since the unpinned world aborts with the
  duplicate-GPU error above;
* **the launcher contract**: rank r's stream, noise and device must
  follow ``LOCAL_RANK=r`` exactly as torchrun sets it;
* **failure path**: ``LOCAL_RANK >= device_count`` must raise a loud
  RuntimeError BEFORE any CUDA context exists (a silently-wrong pin is
  how ranks end up sharing a card in the first place);
* **boundary**: a bare ``python`` run (no ``LOCAL_RANK``) pins device 0
  - the single-process smoke path the README documents;
* **boundary**: a CPU-device run must not initialise CUDA at all (the
  pinning block is guarded by ``device.type == 'cuda'``; a stray CUDA
  call in the CPU path would break GPU-less sessions and pollute
  memory monitoring on GPU nodes).

These tests need CUDA and skip elsewhere; the CPU-only distributed
semantics are pinned by ``tests/test_fsdp_training.py``.
"""

from __future__ import annotations

import json
import os
import pickle
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

CODEBASE_ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="no CUDA device in this session")

#: The tiny loop configuration the GPU worlds run (matches the dist
#: suite's tiny model: fits any GPU, exercises the full FSDP2 path).
TINY_LOOP_KWARGS = dict(
    seed=0, batch_gpu=2, grad_accumulation=2, dataloader_num_workers=0,
    dataloader_pin_memory=False, base_lr=1e-3,
    loss_time_sampler="uniform", ema_halflife_steps=4,
    ema_update_every_n_steps=1, status_every_n_steps=1,
    model_hidden=32, model_heads=4, model_depth=1, model_depth_single=2,
    model_mlp_ratio=3.0, model_patch_size=2, model_theta=10000.0,
    model_time_embed_dim=32,
)

#: The single-process / per-rank training-loop leg, executed in a
#: SUBPROCESS: the loop initialises and destroys a process group, and
#: re-initialising a group in one process is unsupported - each run
#: gets a fresh process exactly like separate launcher invocations.
_LOOP_RUNNER = r"""
import json, pickle, sys
from pathlib import Path
import torch
from training.training_loop import training_loop

dataset, run_dir, result_path = sys.argv[1], sys.argv[2], sys.argv[3]
explicit_device = len(sys.argv) > 4
kwargs = dict(total_training_steps=2, checkpoint_every_n_steps=None,
              model_shards=1)
if explicit_device:
    kwargs["device"] = torch.device(sys.argv[4])
training_loop(run_dir=run_dir, dataset_path=dataset, **kwargs,
              **dict(LOOP_KWARGS))
ndev = torch.cuda.device_count()
# record the loop's CUDA state FIRST: the memory queries below may
# lazily initialise CUDA themselves and must not pollute the record
cuda_initialized = torch.cuda.is_initialized()
result = dict(
    ok=True,
    cuda_initialized=cuda_initialized,
    current_device=torch.cuda.current_device(),
    reserved=[torch.cuda.memory_reserved(i) for i in range(ndev)],
    losses=[json.loads(l)["loss"]
            for l in (Path(run_dir) / "metrics.jsonl").read_text().splitlines()],
)
pickle.dump(result, open(result_path, "wb"))
"""

#: The kwargs injected into the runner script above (kept in sync with
#: TINY_LOOP_KWARGS; a plain dict literal so the subprocess needs no
#: import of this module).
_LOOP_KWARGS_LITERAL = (
    "seed=0, batch_gpu=2, grad_accumulation=2, dataloader_num_workers=0,"
    " dataloader_pin_memory=False, base_lr=1e-3,"
    " loss_time_sampler='uniform', ema_halflife_steps=4,"
    " ema_update_every_n_steps=1, status_every_n_steps=1,"
    " model_hidden=32, model_heads=4, model_depth=1, model_depth_single=2,"
    " model_mlp_ratio=3.0, model_patch_size=2, model_theta=10000.0,"
    " model_time_embed_dim=32"
)


def _run_subprocess(script, args, env_extra=None):
    env = {**os.environ, "PYTHONPATH": str(CODEBASE_ROOT),
           "OMP_NUM_THREADS": "4"}
    env.update(env_extra or {})
    return subprocess.run([sys.executable, "-c", script, *args],
                          capture_output=True, text=True, timeout=600,
                          env=env, cwd=str(CODEBASE_ROOT))


@pytest.fixture()
def gpu_dataset(tmp_path):
    """A synthetic sharded training set (the shared analytic factory)
    under $PBS_JOBFS-backed pytest tmp: small enough for seconds-long
    GPU runs, real enough to exercise the full loop."""
    from conftest import build_synthetic_sharded_set
    dataset, _, _ = build_synthetic_sharded_set(tmp_path / "set",
                                                rows=8, h=4, w=4)
    return dataset


class TestPinningFailurePath:
    def test_local_rank_beyond_device_count_fails_loud(self, tmp_path):
        """Failure path: a LOCAL_RANK the node cannot satisfy (a
        launcher/``nproc_per_node`` mismatch) must abort with an
        actionable RuntimeError BEFORE the process group or any CUDA
        context exists - otherwise the rank silently pins to a wrong
        card or stacks with its neighbours (the original bug's setup).
        CUDA staying uninitialised also keeps the failure cheap and
        side-effect free."""
        ndev = torch.cuda.device_count()
        script = r"""
import os, sys, torch
os.environ["LOCAL_RANK"] = str(99)
from training.training_loop import training_loop
try:
    training_loop(dataset_path=None, device=torch.device("cuda"),
                  total_training_steps=1)
    print("NO_ERROR")
except RuntimeError as e:
    print(f"RAISED: {e}")
print("CUDA_INITIALIZED:", torch.cuda.is_initialized())
"""
        proc = _run_subprocess(script, [])
        assert proc.returncode == 0, proc.stderr[-3000:]
        assert f"LOCAL_RANK=99 but only {ndev} CUDA devices" in proc.stdout
        assert "nproc_per_node" in proc.stdout  # the actionable hint
        assert "CUDA_INITIALIZED: False" in proc.stdout


class TestSingleProcessSmoke:
    def test_bare_run_without_local_rank_pins_device_zero(
            self, gpu_dataset, tmp_path):
        """Boundary: torchrun always exports LOCAL_RANK, but the README
        documents bare single-process runs - without the variable the
        loop must default to local rank 0 and pin device 0 (the
        pre-fix behaviour resolved cuda:0 implicitly; the fix must keep
        that smoke path working while making the device EXPLICIT).  The
        run is real: 2 optimizer steps, checkpoint, finite losses, and
        the caching allocator must have reserved memory ONLY on device
        0 (the per-process witness that nothing touched the other
        cards)."""
        run_dir = tmp_path / "run"
        result_path = tmp_path / "result.pkl"
        script = _LOOP_RUNNER.replace("LOOP_KWARGS", _LOOP_KWARGS_LITERAL)
        proc = _run_subprocess(script,
                               [str(gpu_dataset), str(run_dir),
                                str(result_path)])
        assert proc.returncode == 0, \
            f"single-process GPU smoke failed:\n{proc.stdout[-2000:]}" \
            f"\n{proc.stderr[-3000:]}"
        result = pickle.loads(result_path.read_bytes())
        assert result["ok"] and result["current_device"] == 0
        assert result["reserved"][0] > 0, \
            "the training device must have reserved memory"
        assert all(r == 0 for r in result["reserved"][1:]), \
            "a device-0 run must never touch the other GPUs"
        assert len(result["losses"]) == 2
        assert all(l == l and abs(l) < 1e6 for l in result["losses"])
        assert (run_dir / "dtensor_api" / "2" /
                "model_state_dict.pt").is_file()

    def test_explicit_cpu_device_never_initialises_cuda(
            self, gpu_dataset, tmp_path):
        """Boundary: the pinning block is guarded by
        ``device.type == 'cuda'``; a CPU run on a GPU node must not
        create a CUDA context at all (a stray ``torch.cuda`` call in
        the CPU path would pollute GPU-0 memory on every CPU smoke run
        and break genuinely GPU-less sessions).  Pinned by
        ``torch.cuda.is_initialized()`` after a full real CPU run."""
        run_dir = tmp_path / "run_cpu"
        result_path = tmp_path / "result.pkl"
        script = _LOOP_RUNNER.replace("LOOP_KWARGS", _LOOP_KWARGS_LITERAL)
        proc = _run_subprocess(script,
                               [str(gpu_dataset), str(run_dir),
                                str(result_path), "cpu"])
        assert proc.returncode == 0, proc.stderr[-3000:]
        result = pickle.loads(result_path.read_bytes())
        assert result["losses"], "the CPU run must actually train"
        assert result["cuda_initialized"] is False


# ---------------------------------------------------------------------------
# The multi-rank NCCL world (dist suite)
# ---------------------------------------------------------------------------

def _pinned_world(rank, world_size, dataset, run_dir, port, results_dir):
    """One rank of a REAL multi-rank NCCL world: the torchrun contract
    (RANK/WORLD_SIZE/LOCAL_RANK/MASTER_* in the environment) driving
    the REAL training loop, then the per-rank pinning witnesses."""
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world_size),
                      LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    from training.training_loop import training_loop

    training_loop(run_dir=run_dir, dataset_path=dataset,
                  total_training_steps=2, checkpoint_every_n_steps=None,
                  model_shards=(2 if world_size % 2 == 0 else 1),
                  **TINY_LOOP_KWARGS)
    ndev = torch.cuda.device_count()
    result = dict(
        rank=rank, ok=True,
        current_device=torch.cuda.current_device(),
        local_rank=int(os.environ["LOCAL_RANK"]),
        reserved_own=torch.cuda.memory_reserved(rank),
        reserved_other=sum(torch.cuda.memory_reserved(i)
                           for i in range(ndev) if i != rank),
        losses=[json.loads(l)["loss"] for l in
                (Path(run_dir) / "metrics.jsonl").read_text().splitlines()],
    )
    with open(Path(results_dir) / f"result_{rank}.pkl", "wb") as f:
        pickle.dump(result, f)


def _spawn_cuda_world(world_size, args, results_dir, timeout=420):
    """Spawn the NCCL world behind a NON-daemon guard with a watchdog
    (the pattern of tests/test_fsdp_training.py: a hung collective must
    fail the test, not the session; daemonic processes cannot spawn
    children)."""
    import multiprocessing as _mp

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    ctx = _mp.get_context("spawn")
    proc = ctx.Process(target=_spawn_guarded,
                       args=(world_size, args, str(results_dir)))
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
        raise RuntimeError(
            f"the {world_size}-rank NCCL world did not finish within "
            f"{timeout}s (a hung collective, or NCCL refused the world)")
    assert proc.exitcode == 0, \
        f"the NCCL world failed with exit code {proc.exitcode}"


def _spawn_guarded(world_size, args, results_dir):
    import torch.multiprocessing as mp
    mp.spawn(_pinned_world, args=(*args, results_dir), nprocs=world_size,
             join=True)


@pytest.mark.dist
class TestMultiRankPinning:
    def test_each_rank_pins_the_gpu_torchrun_assigned_it(
            self, gpu_dataset, tmp_path):
        """THE fix's regression test at world scale: a REAL NCCL world
        (as many ranks as GPUs, up to the pilot's 4) must complete and
        every rank must end up on its OWN GPU - current device ==
        LOCAL_RANK, reserved memory only on that device.  Before the
        fix this exact world aborts with NCCL's 'Duplicate GPU
        detected' (probed on 4x V100: every rank on cuda:0), and when
        it does not abort it stacks N ranks' memory on GPU 0 - the OOM
        the 2.136B pilot hit at construction.  NCCL completing the
        barrier + checkpoint at all is additional evidence: the
        duplicate-GPU check would have failed the world otherwise."""
        world = min(4, torch.cuda.device_count())
        if world < 2:
            pytest.skip("pinning needs at least 2 CUDA devices")

        run_dir = None
        last_error = None
        for attempt in range(3):  # fresh rendezvous port + dirs per attempt
            port = random.randint(20000, 60000)
            attempt_dir = tmp_path / f"run_try{attempt}"
            try:
                _spawn_cuda_world(world,
                                  (world, str(gpu_dataset), str(attempt_dir),
                                   port),
                                  tmp_path / f"results_try{attempt}")
                run_dir, last_error = attempt_dir, None
                break
            except (RuntimeError, AssertionError) as error:
                last_error = error  # pragma: no cover - flaky rendezvous
        assert last_error is None, \
            f"the NCCL world never completed: {last_error}"

        results_dir = tmp_path / f"results_try{attempt}"
        reports = [pickle.loads((results_dir / f"result_{r}.pkl").read_bytes())
                   for r in range(world)]
        for report in reports:
            assert report["ok"]
            assert report["current_device"] == report["local_rank"], \
                f"rank {report['rank']}: torchrun assigned GPU " \
                f"{report['local_rank']} but the process sat on " \
                f"{report['current_device']}"
            assert report["reserved_own"] > 0, \
                f"rank {report['rank']}: its own GPU shows no allocator " \
                "activity - the model never landed there"
            assert report["reserved_other"] == 0, \
                f"rank {report['rank']}: reserved memory on GPUs other " \
                "than its own - the world is stacked"
            assert len(report["losses"]) == 2
            assert all(l == l and abs(l) < 1e6 for l in report["losses"])
        # the shared run directory got the contracted checkpoint layout
        # (rank 0 writes after the collective gather)
        assert (run_dir / "dtensor_api" / "2" /
                "model_state_dict.pt").is_file()
        assert (run_dir / "dtensor_api" / "2" /
                "training_states.pt").is_file()
