"""Unit tests for the ``run_trainer.sh`` launcher's cluster sizing and
argument plumbing - WITHOUT MPI, GPUs or real training.

The launcher's multi-node path is exercised through a controlled
environment: a fake modulefile makes ``module load openmpi/4.1.4``
prepend a stub-``mpirun`` directory to PATH, and the stub records the
exact mpirun command line plus the per-node launcher script it was
asked to run (without executing anything).  The stub is reachable ONLY
through the module load, so a passing test also pins that the script
loads MPI in multi-node sessions.

Defect risks mitigated (each cost a real production incident class):

* **local_world_size sized from the SESSION total**: ``PBS_NGPUS``
  counts the GPUs of ALL nodes; using it directly as the per-node
  world size asks torchrun for more ranks per node than there are
  GPUs (``LOCAL_RANK >= device_count`` aborts at startup, or worse a
  smaller mismatch silently stacks ranks onto shared GPUs).  The
  per-node world must be ``PBS_NGPUS / PBS_NNODES``.
* **re-introduced script-side default args** (``--run-dir=...``,
  ``--dataset-path=...``, ...): the launcher must inject NO trainer
  arguments - the ``--config`` file is the single source of truth, and
  a silently-injected default would override it (the
  CLI-overrides-config contract is the launcher's core promise).
* **a non-divisible GPU/node topology** must fail loudly at launch,
  not truncate the world silently mid-run.
* **CPU smoke runs** (no GPUs) must still honour ``LOCAL_WORLD_SIZE``
  in multi-node sessions.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

CODEBASE_ROOT = Path(__file__).resolve().parents[1]
RUN_TRAINER = CODEBASE_ROOT / "run_trainer.sh"

#: A fake two-node GPU topology: 8 GPUs over 2 nodes = 4 per node.
FAKE_HOSTS = ("fake-gpu-node-1", "fake-gpu-node-2")


def _module_function_env() -> dict:
    """A minimal ``module`` shell function for the launcher's subprocess.

    The real sessions inherit the exported function from the
    environment; the test injects its own deterministic copy that
    talks to the same modulecmd.tcl, so the test does not depend on
    how pytest itself was launched.
    """
    moduleshome = os.environ.get("MODULESHOME", "/opt/Modules/v4.3.0")
    modulecmd = Path(moduleshome) / "libexec" / "modulecmd.tcl"
    if not modulecmd.is_file():
        pytest.skip(f"environment-modules not found at {moduleshome}")
    func = "() {  eval `/usr/bin/tclsh "
    func += str(modulecmd) + ' bash "$@"`;\n}'
    return {"BASH_FUNC_module%%": func, "MODULESHOME": moduleshome}


class LauncherHarness:
    """The controlled environment + a driver for one script invocation."""

    def __init__(self, tmp_path: Path):
        self.tmp_path = tmp_path
        self.record = tmp_path / "mpirun_record.txt"

        # the mpirun stub: records its argv and the generated per-node
        # launcher, then exits successfully WITHOUT launching anything
        stub_dir = tmp_path / "stub"
        stub_dir.mkdir()
        (stub_dir / "mpirun").write_text(
            "#!/bin/bash\n"
            "record=\"${MPIRUN_RECORD:?}\"\n"
            "last=\"${@: -1}\"\n"
            "{\n"
            "  printf 'ARG %q\\n' \"$@\"\n"
            "  echo \"LAUNCHER_FILE $last\"\n"
            "  echo '---- launcher content ----'\n"
            "  cat \"$last\"\n"
            "} > \"$record\"\n"
            "exit 0\n")
        (stub_dir / "mpirun").chmod(0o755)

        # the fake openmpi/4.1.4 modulefile: loading it puts ONLY the
        # stub directory on PATH - so the script finds mpirun if and
        # only if it ran `module load openmpi/4.1.4`
        mod_root = tmp_path / "modules"
        (mod_root / "openmpi").mkdir(parents=True)
        (mod_root / "openmpi" / "4.1.4").write_text(
            "#%Module1.0\n"
            f"prepend-path PATH {stub_dir}\n")
        self.module_root = mod_root

        # a fake PBS nodefile
        self.hostfile = tmp_path / "nodefile"
        self.hostfile.write_text("\n".join(FAKE_HOSTS) + "\n")

    def env(self, *, pbs_ngpus=None, pbs_nnodes=None, local_world_size=None,
            modulepath=None) -> dict:
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.tmp_path),
            "TMPDIR": str(self.tmp_path),
            "MPIRUN_RECORD": str(self.record),
            "PBS_NODEFILE": str(self.hostfile),
        }
        env.update(_module_function_env())
        env["MODULEPATH"] = str(modulepath or self.module_root)
        if pbs_ngpus is not None:
            env["PBS_NGPUS"] = str(pbs_ngpus)
        if pbs_nnodes is not None:
            env["PBS_NNODES"] = str(pbs_nnodes)
        if local_world_size is not None:
            env["LOCAL_WORLD_SIZE"] = str(local_world_size)
        return env

    def run(self, args, **env_kwargs):
        self.record.unlink(missing_ok=True)
        proc = subprocess.run(
            ["bash", str(RUN_TRAINER), *args],
            cwd=CODEBASE_ROOT, env=self.env(**env_kwargs),
            capture_output=True, text=True, timeout=120)
        self.last_proc = proc
        return proc

    def mpirun_record(self) -> str:
        assert self.record.is_file(), \
            f"the mpirun stub was never invoked:\n" \
            f"{self.last_proc.stdout}\n{self.last_proc.stderr}"
        return self.record.read_text()


@pytest.fixture()
def harness(tmp_path):
    return LauncherHarness(tmp_path)


class TestMultiNodeSizing:
    def test_local_world_size_is_the_per_node_share(self, harness):
        """THE sizing fix: PBS_NGPUS is the SESSION total (all nodes);
        a 2-node session with 8 GPUs must run 8 / 2 = 4 ranks per node
        - never 8 on one node (LOCAL_RANK past the device count
        aborts) and never a silent truncation."""
        proc = harness.run(
            ["--config", "/tmp/some_config.py", "--seed", "3"],
            pbs_ngpus=8, pbs_nnodes=2)
        assert proc.returncode == 0, proc.stderr
        rec = harness.mpirun_record()
        assert "--nproc_per_node=4" in rec
        assert "--nnodes=2" in rec

    @pytest.mark.parametrize("ngpus,nodes,per_node", [
        (4, 2, 2),   # minimal multi-node GPU layout
        (6, 2, 3),   # odd per-node share
        (2, 2, 1),   # one GPU per node
    ])
    def test_per_node_division(self, harness, ngpus, nodes, per_node):
        """The division must hold for every topology the batch system
        can hand out, not just the pilot's 8-GPU session."""
        proc = harness.run(["--config", "/tmp/c.py"],
                           pbs_ngpus=ngpus, pbs_nnodes=nodes)
        assert proc.returncode == 0, proc.stderr
        rec = harness.mpirun_record()
        assert f"--nproc_per_node={per_node}" in rec

    def test_rendezvous_lands_on_the_first_host(self, harness):
        """Rank 0's node hosts the c10d rendezvous; a wrong endpoint
        host hangs every multi-node launch at startup."""
        proc = harness.run(["--config", "/tmp/c.py"],
                           pbs_ngpus=8, pbs_nnodes=2)
        assert proc.returncode == 0, proc.stderr
        rec = harness.mpirun_record()
        assert f"--rdzv_endpoint='{FAKE_HOSTS[0]}:29601'" in rec

    def test_mpirun_gets_the_node_count_and_hostfile(self, harness):
        """mpirun must launch exactly one torchrun per node (-np) and
        place them with the PBS nodefile - a wrong -np starts too few
        (the world never forms) or too many (stray ranks abort)."""
        proc = harness.run(["--config", "/tmp/c.py"],
                           pbs_ngpus=8, pbs_nnodes=2)
        assert proc.returncode == 0, proc.stderr
        rec = harness.mpirun_record()
        assert "ARG -np" in rec
        assert "ARG 2" in rec
        assert f"ARG --hostfile" in rec
        assert f"ARG {harness.hostfile}" in rec

    def test_environment_symmetry_across_nodes(self, harness):
        """mpirun exports ONLY the -x flagged variables to the remote
        nodes.  trainer.py sizes its CPU-thread pool from
        OMP_NUM_THREADS/PBS_NCPUS; without exporting them the LOCAL
        node's ranks and the REMOTE node's ranks would run with
        different thread budgets (asymmetric stragglers in every
        collective)."""
        proc = harness.run(["--config", "/tmp/c.py"],
                           pbs_ngpus=8, pbs_nnodes=2)
        assert proc.returncode == 0, proc.stderr
        rec = harness.mpirun_record()
        for flag in ("-x", "OMP_NUM_THREADS", "PBS_NCPUS",
                     "LD_LIBRARY_PATH", "PATH"):
            assert f"ARG {flag}" in rec

    def test_launcher_script_lives_on_a_shared_filesystem(self, harness):
        """The per-node launcher script must NOT land in mktemp's
        default $TMPDIR: on PBS that is the NODE-LOCAL jobfs, the
        remote nodes cannot read it and their bash exits 127 ("No such
        file or directory") - the exact multi-node launch failure.  It
        must be staged inside the codebase directory, which every node
        reads trainer.py from (shared by construction)."""
        proc = harness.run(["--config", "/tmp/c.py"],
                           pbs_ngpus=8, pbs_nnodes=2)
        assert proc.returncode == 0, proc.stderr
        rec = harness.mpirun_record()
        marker = "LAUNCHER_FILE "
        assert marker in rec
        launcher_path = Path(rec.split(marker, 1)[1].splitlines()[0])
        assert launcher_path.parent == CODEBASE_ROOT, \
            f"launcher staged in {launcher_path.parent} - the remote " \
            "node cannot read node-local storage"
        assert launcher_path.name.startswith(".run_trainer_launcher.")


class TestLauncherInjectsNoDefaults:
    def test_no_default_trainer_args_are_injected(self, harness):
        """The removed default_args must stay removed: any silently
        injected --run-dir/--dataset-path/--batch-gpu/... would
        override the --config file (argparse last-wins) and train a
        different run than the operator wrote."""
        proc = harness.run(
            ["--config", "/tmp/my_run_config.py",
             "--total-training-steps", "100"],
            pbs_ngpus=8, pbs_nnodes=2)
        assert proc.returncode == 0, proc.stderr
        rec = harness.mpirun_record()
        for injected in ("--run-dir", "--dataset-path", "--batch-gpu",
                         "--grad-accumulation", "--model-shards"):
            assert injected not in rec, \
                f"the launcher injected {injected!r} - settings must " \
                "come from the config file / CLI only"

    def test_caller_arguments_pass_through_verbatim(self, harness):
        """Everything after the script's own plumbing must reach
        trainer.py exactly once and in order - a dropped or reordered
        flag silently trains a different run."""
        args = ["--config", "/tmp/my_run_config.py", "--seed", "3",
                "--total-training-steps", "100"]
        proc = harness.run(args, pbs_ngpus=8, pbs_nnodes=2)
        assert proc.returncode == 0, proc.stderr
        rec = harness.mpirun_record()
        for arg in args:
            assert arg in rec, f"{arg!r} did not survive the launcher"
        assert "trainer.py" in rec

    def test_quoted_arguments_stay_single_words(self, harness):
        """A config path containing a space must arrive on the remote
        node as ONE argument (printf %q) - a word-split path breaks
        the launch only on nodes with different shell environments."""
        spaced = "/tmp/my configs/run.py"
        proc = harness.run(["--config", spaced], pbs_ngpus=8, pbs_nnodes=2)
        assert proc.returncode == 0, proc.stderr
        rec = harness.mpirun_record()
        assert "/tmp/my\\ configs/run.py" in rec


class TestMultiNodeNeedsMpi:
    def test_module_load_openmpi_is_required_for_multi_node(self, harness):
        """The stub mpirun is reachable ONLY through
        `module load openmpi/4.1.4`.  With a MODULEPATH that has no
        such module the load fails and the launch must ABORT (set -e):
        never a silently single-node run of a multi-node job, and
        nothing may launch.  Every passing test above is the positive
        control - mpirun was found only because the module was
        loaded."""
        empty_modules = harness.tmp_path / "empty_modules"
        empty_modules.mkdir(exist_ok=True)
        proc = harness.run(["--config", "/tmp/c.py"], pbs_ngpus=8,
                           pbs_nnodes=2, modulepath=empty_modules)
        assert proc.returncode != 0
        assert "openmpi/4.1.4" in (proc.stderr + proc.stdout), \
            "the failure must name the module it could not load"
        assert not harness.record.exists(), \
            "mpirun ran without the openmpi module - the script must " \
            "load openmpi/4.1.4 first"


class TestTopologyFailurePaths:
    def test_non_divisible_gpu_count_fails_loudly(self, harness):
        """9 GPUs over 2 nodes has no per-node world size; guessing
        (floor = 4 loses a GPU silently, ceil = 5 overcommits a node)
        is exactly the silent-corruption class this must prevent."""
        proc = harness.run(["--config", "/tmp/c.py"],
                           pbs_ngpus=9, pbs_nnodes=2)
        assert proc.returncode != 0
        assert "not divisible" in (proc.stderr + proc.stdout)
        assert not harness.record.exists(), "nothing must launch"

    def test_fewer_gpus_than_nodes_fails_loudly(self, harness):
        """1 GPU over 2 nodes cannot give every node a rank - fail at
        launch, not at the rendezvous timeout."""
        proc = harness.run(["--config", "/tmp/c.py"],
                           pbs_ngpus=1, pbs_nnodes=2)
        assert proc.returncode != 0
        assert "smaller than the node count" in (proc.stderr + proc.stdout)


class TestCpuSmokeRuns:
    def test_local_world_size_used_when_no_gpus(self, harness):
        """Sessions without GPUs (CPU smoke runs) must size the
        per-node world from LOCAL_WORLD_SIZE even in multi-node
        sessions - the GPU branch must not swallow it."""
        proc = harness.run(["--config", "/tmp/c.py"], pbs_ngpus=0,
                           pbs_nnodes=2, local_world_size=3)
        assert proc.returncode == 0, proc.stderr
        rec = harness.mpirun_record()
        assert "--nproc_per_node=3" in rec

    def test_local_world_size_defaults_to_four(self, harness):
        """The documented CPU default: 4 processes = a 2x2
        (replicate x shard) mesh."""
        proc = harness.run(["--config", "/tmp/c.py"], pbs_ngpus=0,
                           pbs_nnodes=2)
        assert proc.returncode == 0, proc.stderr
        rec = harness.mpirun_record()
        assert "--nproc_per_node=4" in rec
