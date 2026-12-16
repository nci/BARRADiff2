"""Tests for the builder's ray cluster-ownership contract.

The sharded entrypoint runs the builder once per seed, each in its own
process.  The production bug this module guards against: seed N's
``ray.shutdown()`` used to return before its cluster processes had
exited (and a process stuck in an uninterruptible syscall - e.g. the
GCS's RocksDB fsync on slow storage - can survive even SIGKILL for a
while), while seed N+1's ``ray.init(address="auto")`` resolves an
existing cluster by scanning EVERY process on the machine (psutil) for
a live raylet.  When the two overlapped, seed N+1 attached to seed N's
foreign, half-dead cluster - a cluster it never owns and therefore
never shuts down - and its build was killed out from under it the
moment that cluster finished dying (measured: "Failed to connect to
GCS within 60 seconds. GCS may have been killed ... The program will
terminate"; owner-died object errors are the other face of the same
event).

Contract under test (build_training_set):

* the driver attaches ONLY to a cluster the user explicitly named
  (``$RAY_ADDRESS``) or a LIVE ``ray start`` cluster (the
  ray_current_cluster file, probed; a stale file is deleted);
* every other case - in particular a live raylet found by the legacy
  machine-wide scan - starts a FRESH local cluster owned by the
  driver;
* the driver kills its VAE actors before every disconnect (an
  attached external cluster must not be left holding the driver's
  CPUs/memory after the driver exits);
* an owned cluster is torn down with
  ``ray.shutdown(wait_for_processes=True)`` and the teardown is
  verified by process scan, on EVERY exit path (success, task abort,
  driver exception).
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from helpers import (ForeignRayCluster, apply_synth_env, find_ray_processes,
                     find_session_pids)
from test_build_training_set import (REPO_ROOT, _argv,
                                     _setup_fake_cluster)
from training_data_builder import build_training_set as bts
from training_data_builder.build_training_set import (
    _address_reachable, _kill_worker_actors, main, resolve_attach_address,
)


# ---------------------------------------------------------------------------
# Unit: the attach decision (no cluster is started here)
# ---------------------------------------------------------------------------


class TestResolveAttachAddress:
    """resolve_attach_address is the policy heart of the fix: it must
    never return a discovery-scan hit, and must self-heal stale
    `ray start` metadata.  Every case pins one clause of that policy -
    a silent regression here is exactly the multi-seed crash coming
    back."""

    def test_no_request_no_file_means_own_cluster(self, tmp_path):
        """Happy path: nothing asked, nothing found -> None (the driver
        starts and owns a fresh local cluster).  The default of every
        seed run in the sharded entrypoint."""
        assert resolve_attach_address(
            ray_temp_dir=str(tmp_path / "ray")) is None

    def test_ray_address_wins_over_everything(self, tmp_path, monkeypatch):
        """An explicit $RAY_ADDRESS is the user's intent: returned
        verbatim, even when a ray_current_cluster file also exists
        (and even when the address is dead - failing loudly at
        ray.init is the caller's job, not this policy's)."""
        ray_dir = tmp_path / "ray"
        ray_dir.mkdir()
        (ray_dir / "ray_current_cluster").write_text("10.0.0.1:5000")
        monkeypatch.setenv("RAY_ADDRESS", "10.9.8.7:6379")
        assert resolve_attach_address(ray_temp_dir=str(ray_dir)) \
            == "10.9.8.7:6379"

    def test_ray_address_auto_is_an_explicit_opt_in(self, monkeypatch):
        """$RAY_ADDRESS=auto: the user explicitly asked for ray's legacy
        machine-wide discovery; pass it through (the builder logs the
        warning that re-creates the stale-attach hazard)."""
        monkeypatch.setenv("RAY_ADDRESS", "auto")
        assert resolve_attach_address() == "auto"

    @pytest.mark.parametrize("value", ["", "   "])
    def test_blank_ray_address_is_ignored(self, tmp_path, monkeypatch,
                                          value):
        """Boundary: an empty/whitespace $RAY_ADDRESS must not short-
        circuit the policy (it is not a request - a bare whitespace
        address would crash ray.init)."""
        monkeypatch.setenv("RAY_ADDRESS", value)
        assert resolve_attach_address(
            ray_temp_dir=str(tmp_path / "ray")) is None

    def test_live_ray_start_file_attaches(self, tmp_path):
        """A ray_current_cluster file (written only by `ray start`)
        pointing at a LIVE address -> attach to that shared cluster.
        The intended multi-driver use case must keep working."""
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        try:
            addr = f"127.0.0.1:{listener.getsockname()[1]}"
            ray_dir = tmp_path / "ray"
            ray_dir.mkdir()
            (ray_dir / "ray_current_cluster").write_text(addr)
            assert resolve_attach_address(ray_temp_dir=str(ray_dir)) == addr
        finally:
            listener.close()

    def test_stale_ray_start_file_is_deleted(self, tmp_path):
        """A ray_current_cluster file whose address is DEAD is stale
        metadata of a gone cluster: the policy must return None (fresh
        local cluster) AND delete the file, so the next driver does not
        re-probe the same dead port for the rest of the job."""
        free = socket.socket()
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
        free.close()  # now (almost certainly) nothing listens there
        assert not _address_reachable(f"127.0.0.1:{port}", timeout=0.5)

        ray_dir = tmp_path / "ray"
        ray_dir.mkdir()
        stale = ray_dir / "ray_current_cluster"
        stale.write_text(f"127.0.0.1:{port}")
        assert resolve_attach_address(ray_temp_dir=str(ray_dir)) is None
        assert not stale.exists(), "the stale file must be self-healed"

    def test_malformed_file_address_treated_as_stale(self, tmp_path):
        """Boundary: a garbage file content is neither attachable nor
        probeable - it must be deleted, not crash the driver."""
        ray_dir = tmp_path / "ray"
        ray_dir.mkdir()
        stale = ray_dir / "ray_current_cluster"
        stale.write_text("definitely-not-an-address")
        assert resolve_attach_address(ray_temp_dir=str(ray_dir)) is None
        assert not stale.exists()

    def test_temp_dirs_are_isolated(self, tmp_path):
        """The file lookup must honour ray_temp_dir (the driver passes
        ray's own default; tests pass an isolated one): a file in dir A
        must be invisible to a lookup of dir B."""
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        try:
            addr = f"127.0.0.1:{listener.getsockname()[1]}"
            dir_a, dir_b = tmp_path / "a", tmp_path / "b"
            dir_a.mkdir()
            (dir_a / "ray_current_cluster").write_text(addr)
            assert resolve_attach_address(ray_temp_dir=str(dir_a)) == addr
            dir_b.mkdir()
            assert resolve_attach_address(ray_temp_dir=str(dir_b)) is None
        finally:
            listener.close()


class TestAddressReachable:
    def test_live_port(self):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        try:
            assert _address_reachable(
                f"127.0.0.1:{listener.getsockname()[1]}")
        finally:
            listener.close()

    def test_dead_port_and_garbage(self):
        free = socket.socket()
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
        free.close()
        assert not _address_reachable(f"127.0.0.1:{port}", timeout=0.5)
        assert not _address_reachable("no-port-here")
        assert not _address_reachable("host:notaport")


# ---------------------------------------------------------------------------
# Unit: killing the driver's actors before disconnect
# ---------------------------------------------------------------------------


class TestKillWorkerActors:
    """_kill_worker_actors must always run (both teardown paths) and
    must never let one dead actor break the rest or the build."""

    def test_every_actor_killed_with_no_restart(self, monkeypatch):
        killed = []

        class _Recorder:
            @staticmethod
            def kill(actor, **kwargs):
                killed.append((actor, kwargs))

        monkeypatch.setattr(bts, "ray", _Recorder())
        actors = [object(), object()]
        _kill_worker_actors(actors)
        assert [a for a, _ in killed] == actors
        assert all(k == {"no_restart": True} for _, k in killed)

    def test_one_dead_actor_does_not_stop_the_rest(self, monkeypatch):
        """Failure path: a cluster that is already dying answers the
        first kill with an error; the remaining actors must still be
        killed (the loop must not stop at the first failure) and no
        exception may escape into the build's result."""
        attempted = []

        class _Recorder:
            def kill(self, actor, **kwargs):
                attempted.append(actor)
                if len(attempted) == 1:
                    raise ConnectionError("gcs gone")

        monkeypatch.setattr(bts, "ray", _Recorder())
        actors = [object(), object(), object()]
        _kill_worker_actors(actors, logger=None)
        assert attempted == actors, \
            "every actor must be attempted, even after a failed kill"

    def test_empty_list_is_a_noop(self, monkeypatch):
        class _Recorder:
            def kill(self, *a, **k):
                raise AssertionError("must not be called")

        monkeypatch.setattr(bts, "ray", _Recorder())
        _kill_worker_actors([])


# ---------------------------------------------------------------------------
# The driver loop's lifecycle contract (fake ray, in-process)
# ---------------------------------------------------------------------------


@pytest.fixture()
def hermetic_attach_env(monkeypatch, tmp_path):
    """Make the attach decision hermetic: no RAY_ADDRESS, and the
    ray_current_cluster lookup pointed at an empty per-test dir (the
    driver reads ray's default $TMPDIR/ray - redirect TMPDIR)."""
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    (tmp_path / "ray").mkdir()
    return tmp_path


@pytest.fixture()
def synth_env_tiny_local(synth_tree, monkeypatch):
    """Synthetic roots + tiny-VAE mode (local copy of the same fixture
    in test_build_training_set - fixtures are not importable)."""
    apply_synth_env(monkeypatch, synth_tree)
    monkeypatch.setenv("TDB_USE_TINY_VAE", "1")


class TestDriverLifecycleContract:
    def test_owned_cluster_wait_shutdown_actor_kill(self, synth_env_tiny_local,
                                                    tiny_runner, monkeypatch,
                                                    tmp_path,
                                                    hermetic_attach_env):
        """Happy path: with no cluster requested, the driver starts its
        OWN local cluster (no address in the ray.init kwargs - never a
        discovery hit), kills all of its actors before disconnect, and
        shuts down with wait_for_processes=True (the serialisation
        guarantee the next seed's run relies on)."""
        out = tmp_path / "out"
        fake_ray, actor_class = _setup_fake_cluster(monkeypatch, tiny_runner,
                                                    num_cpus=2)
        main(_argv(out, total=2, seed=5, extra=("--max-workers", "2")))
        assert "address" not in fake_ray.init_kwargs
        assert fake_ray.init_kwargs.get("num_cpus") == 2
        assert [a for a, _ in fake_ray.killed] == actor_class.handles
        assert fake_ray.shutdowns == [{"wait_for_processes": True}]

    def test_never_passes_auto_to_init(self, synth_env_tiny_local,
                                       tiny_runner, monkeypatch, tmp_path,
                                       hermetic_attach_env):
        """THE regression pin for the root cause: the driver must never
        call ray.init(address="auto") - that is the mode whose
        machine-wide psutil scan reattaches a seed to the previous
        seed's dying cluster.  A live foreign cluster must not change
        the decision (the scan is not even consulted)."""
        out = tmp_path / "out"
        fake_ray, _ = _setup_fake_cluster(monkeypatch, tiny_runner, num_cpus=2)
        main(_argv(out, total=1, seed=5, extra=("--max-workers", "2")))
        assert fake_ray.init_kwargs.get("address", None) != "auto"
        assert "address" not in fake_ray.init_kwargs

    def test_attached_cluster_disconnect_only_and_actors_killed(
            self, synth_env_tiny_local, tiny_runner, monkeypatch, tmp_path,
            hermetic_attach_env):
        """$RAY_ADDRESS set: the driver attaches to the named cluster
        (address passed through, no num_cpus - the cluster's own
        sizing), does NOT wait for processes it did not start
        (shutdown without wait_for_processes), but still kills its
        actors first (they must not keep holding CPUs/memory on a
        cluster that outlives the driver)."""
        out = tmp_path / "out"
        fake_ray, actor_class = _setup_fake_cluster(monkeypatch, tiny_runner,
                                                    num_cpus=2)
        monkeypatch.setenv("RAY_ADDRESS", "10.1.2.3:6379")
        main(_argv(out, total=2, seed=5, extra=("--max-workers", "2")))
        assert fake_ray.init_kwargs.get("address") == "10.1.2.3:6379"
        assert "num_cpus" not in fake_ray.init_kwargs
        assert [a for a, _ in fake_ray.killed] == actor_class.handles
        assert fake_ray.shutdowns == [{}]

    def test_task_abort_still_tears_down(self, synth_env_tiny_local,
                                         tiny_runner, monkeypatch, tmp_path,
                                         hermetic_attach_env):
        """Failure path: the 30-attempt task abort raises out of the
        build loop - the finally block must STILL kill the actors and
        wait-shutdown the owned cluster (an abandoned cluster here is
        precisely the stale input of the next seed's crash)."""
        out = tmp_path / "out"
        fake_ray, actor_class = _setup_fake_cluster(
            monkeypatch, tiny_runner, num_cpus=2, always_raise=True)
        with pytest.raises(Exception, match="failed too many times"):
            main(_argv(out, total=1, seed=5, extra=("--max-workers", "2")))
        assert [a for a, _ in fake_ray.killed] == actor_class.handles
        assert fake_ray.shutdowns == [{"wait_for_processes": True}]

    def test_exception_before_actor_creation_is_not_masked(
            self, synth_env_tiny_local, tiny_runner, monkeypatch, tmp_path,
            hermetic_attach_env):
        """Failure path: the build raises BEFORE any actor exists
        (here: the fake cluster advertises no CPU resource at all) -
        the finally block must run the empty teardown and the ORIGINAL
        exception must propagate unchanged (a finally that swallows or
        replaces it would hide the real failure)."""
        out = tmp_path / "out"
        fake_ray, _ = _setup_fake_cluster(monkeypatch, tiny_runner, num_cpus=2)
        monkeypatch.setattr(fake_ray, "cluster_resources", lambda: {})
        with pytest.raises(KeyError):
            main(_argv(out, total=1, seed=5, extra=("--max-workers", "2")))
        assert fake_ray.killed == []
        assert fake_ray.shutdowns == [{"wait_for_processes": True}]


# ---------------------------------------------------------------------------
# Real ray lifecycle (marked: boots actual clusters)
# ---------------------------------------------------------------------------


def _builder_env(synth_tree, extra=None):
    env = dict(os.environ)
    env.update(synth_tree["env"])
    env.update({"TDB_USE_TINY_VAE": "1", "TDB_DEBUG_RAY": "1",
                "RAY_ENABLE_UV_RUN_RUNTIME_ENV": "0", "OMP_NUM_THREADS": "4"})
    if extra:
        env.update(extra)
    return env


def _builder_argv(out_root, total, seed, workers=2):
    return [sys.executable, "-u", "-m",
            "training_data_builder.build_training_set",
            "--var", "tas", "--total-samples", str(total),
            "--output-root", str(out_root), "--seed", str(seed),
            "--max-workers", str(workers), "--patch-size", "64",
            "--start-time", "2022-01-01T00:00:00",
            "--end-time", "2022-01-01T02:00:00",
            "--shape-probe-time", "2022-01-01T01:00:00"]


def _debug_lines(text):
    return [ln for ln in text.splitlines() if "TDB_DEBUG_RAY" in ln]


def _builder_session(text):
    m = re.search(r"post-init:.*session=(session_\S+)",
                  "\n".join(_debug_lines(text)))
    return m.group(1) if m else None


@pytest.mark.ray
class TestRealRayLifecycle:
    """The root-cause regression, end to end: a FOREIGN live cluster
    (a previous run's cluster whose driver is gone) must be ignored by
    the builder, which owns its own cluster and survives the foreign
    cluster's death.  The builder runs in its OWN process - the
    sharded entrypoint's exact topology (one builder process per
    seed)."""

    def test_builder_ignores_foreign_live_cluster(self, synth_tree, tmp_path):
        """The definitive reproduction of the production crash, now
        expected to PASS: a stale cluster (driver exec'd away - exactly
        what a previous seed's unclean teardown leaves behind) is alive
        and machine-wide visible while the builder runs.  The builder
        must (1) start its own cluster (not attach), (2) complete the
        build, (3) leave the foreign cluster untouched while it is
        still alive, and (4) leave NO process of its own cluster
        behind (the verified teardown the next seed relies on)."""
        out = tmp_path / "out"
        with ForeignRayCluster(num_cpus=2) as foreign:
            proc = subprocess.run(
                _builder_argv(out, 2, 5),
                cwd=REPO_ROOT, env=_builder_env(synth_tree),
                capture_output=True, text=True, timeout=420)
            assert proc.returncode == 0, \
                proc.stdout[-3000:] + proc.stderr[-1000:]
            assert "attached_to_existing_cluster=False" in proc.stdout
            session = _builder_session(proc.stdout)
            assert session is not None
            assert session != foreign.session_name, \
                "the builder attached to the foreign cluster (root cause!)"
            # (3) the foreign cluster is still up and untouched while we
            # are still inside the context manager:
            assert foreign.alive()
            assert find_session_pids(foreign.session_name)
            # (4) nothing of the builder's own session may remain:
            assert not find_session_pids(session), \
                f"leftover processes of the builder's own cluster " \
                f"{session}: {find_session_pids(session)}"
        # __exit__ kills the foreign parent here; its cascade must have
        # removed the foreign session.
        # VENDORED PATCH (ray-version compatibility): the deadline is
        # 180 s because on stock ray (e.g. 2.47, the ray of the barradiff
        # venv) the killed parent's PDEATHSIG cascade reaps the GCS and
        # the raylet instantly but ORPHANS the raylet's io workers - they
        # exit on their own liveness timeout, measured at ~66 s here
        # (they are this test's own artefacts, reparented to init, and
        # never affect the builder under test).
        deadline = time.monotonic() + 180
        while find_session_pids(foreign.session_name) \
                and time.monotonic() < deadline:
            time.sleep(0.5)
        assert not find_session_pids(foreign.session_name)

    def test_builder_survives_foreign_cluster_death_mid_build(self, synth_tree,
                                                              tmp_path):
        """The crash itself, neutralised: the foreign cluster is
        SIGKILLed WHILE the builder is mid-build.  With the old code
        (auto attach) the builder was running on that cluster and died
        with it ("Failed to connect to GCS within 60 seconds ... The
        program will terminate", exit 1); with the fix it is on its
        own cluster and must complete cleanly regardless of when the
        foreign death lands."""
        out = tmp_path / "out"
        with ForeignRayCluster(num_cpus=2) as foreign:
            proc = subprocess.Popen(
                _builder_argv(out, 8, 3),
                cwd=REPO_ROOT, env=_builder_env(synth_tree),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True)
            time.sleep(10)  # the builder is initialised and building
            foreign.kill()  # the foreign cluster dies under the build
            outdata, _ = proc.communicate(timeout=420)
        assert proc.returncode == 0, outdata[-4000:]
        session = _builder_session(outdata)
        assert session is not None
        assert session != foreign.session_name
        assert not find_session_pids(session)

    def test_ray_address_attaches_kills_actors_keeps_cluster(self, synth_tree,
                                                             tmp_path):
        """The shared-cluster use case must survive the fix: with
        $RAY_ADDRESS naming a live cluster, the builder ATTACHES (same
        session as the foreign cluster), completes, kills its own
        actors (no default_worker of that session may survive) and
        leaves the cluster running (it is the user's)."""
        out = tmp_path / "out"
        with ForeignRayCluster(num_cpus=2) as foreign:
            proc = subprocess.run(
                _builder_argv(out, 2, 9),
                cwd=REPO_ROOT,
                env=_builder_env(synth_tree,
                                 extra={"RAY_ADDRESS": foreign.gcs_address}),
                capture_output=True, text=True, timeout=420)
            assert proc.returncode == 0, proc.stdout[-3000:]
            assert "attached_to_existing_cluster=True" in proc.stdout
            session = _builder_session(proc.stdout)
            assert session == foreign.session_name
            # the user's cluster must still be up ...
            assert foreign.alive()
            assert find_session_pids(foreign.session_name)
            # ... but none of the builder's actors (default_worker
            # processes of that session) may survive the disconnect:
            workers = [pid for pid, argv in find_ray_processes().items()
                       if foreign.session_name in " ".join(argv)
                       and len(argv) > 1
                       and argv[1].endswith("default_worker.py")]
            assert not workers, \
                f"builder actors left on the shared cluster: {workers}"

    def test_stale_ray_start_file_self_heals_in_driver(self, synth_tree,
                                                       tmp_path):
        """A ray_current_cluster file (the `ray start` metadata) naming
        a DEAD cluster must not sink the driver: it is probed, deleted
        (self-heal), and the driver starts its own cluster."""
        # VENDORED PATCH (ray-version compatibility): the hardened ray
        # build this suite was written against moved the temp-dir helper
        # to ray._common.utils.get_default_ray_temp_dir; stock ray
        # (e.g. 2.47, the ray of the barradiff venv) keeps it as
        # ray._private.utils.get_ray_temp_dir.  Resolve it across builds
        # so the test still targets ray's REAL default temp dir (the
        # dir the driver reads when the caller passes no ray_temp_dir).
        try:
            from ray._common import utils as ray_common_utils
            get_temp_dir = getattr(ray_common_utils,
                                   "get_default_ray_temp_dir", None)
        except ImportError:
            get_temp_dir = None
        if get_temp_dir is None:
            from ray._private import utils as ray_private_utils
            get_temp_dir = ray_private_utils.get_ray_temp_dir

        ray_temp_dir = Path(get_temp_dir())
        stale_file = ray_temp_dir / "ray_current_cluster"
        # a PRE-EXISTING file may name a live `ray start` cluster: the
        # test must not destroy (or misjudge) someone's real cluster
        if stale_file.exists() and _address_reachable(
                stale_file.read_text().strip()):
            pytest.skip("a live `ray start` cluster is registered in "
                        f"{stale_file}; the stale-file path is not "
                        "testable while it exists")

        free = socket.socket()
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
        free.close()
        assert not _address_reachable(f"127.0.0.1:{port}", timeout=0.5)

        saved = stale_file.read_text() if stale_file.exists() else None
        ray_temp_dir.mkdir(parents=True, exist_ok=True)
        stale_file.write_text(f"127.0.0.1:{port}")
        try:
            out = tmp_path / "out"
            proc = subprocess.run(
                _builder_argv(out, 2, 13),
                cwd=REPO_ROOT, env=_builder_env(synth_tree),
                capture_output=True, text=True, timeout=420)
            assert proc.returncode == 0, proc.stdout[-3000:]
            assert "attached_to_existing_cluster=False" in proc.stdout
            assert not stale_file.exists(), \
                "the stale ray_current_cluster file must be self-healed"
        finally:
            if saved is not None:
                stale_file.write_text(saved)
            elif stale_file.exists():
                stale_file.unlink()

    def test_build_leaves_no_ray_process_at_all(self, synth_tree, tmp_path):
        """The post-condition every seed loop relies on: after a
        complete build (own cluster), the machine-wide ray process set
        is exactly the pre-build set - the teardown was real, not just
        signalled."""
        out = tmp_path / "out"
        before = find_ray_processes()
        proc = subprocess.run(
            _builder_argv(out, 2, 11),
            cwd=REPO_ROOT, env=_builder_env(synth_tree),
            capture_output=True, text=True, timeout=420)
        assert proc.returncode == 0, proc.stdout[-3000:]
        time.sleep(1)  # give any straggler a moment to show itself
        after = find_ray_processes()
        leftovers = {pid: after[pid][:3] for pid in set(after) - set(before)}
        assert not leftovers, f"builder left ray processes behind: {leftovers}"
