"""Small helpers shared by the training-data-builder tests.

Lives in its own module (not conftest.py): the vendored suite under
``tests/vendor`` ships its own ``conftest.py``, and a bare
``import conftest`` from a test module binds to whichever conftest is
first on ``sys.path`` at import time - a name-collision trap.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np


def apply_synth_env(monkeypatch, synth_info):
    """Point the ``TDB_*`` dataset-root overrides of
    ``training_data_builder.training_data`` at a synthetic tree.

    The roots are resolved at *call* time (not import time), so setting
    the environment here redirects every subsequent loader call.
    """
    for key, value in synth_info["env"].items():
        monkeypatch.setenv(key, value)


def pooled_channel_moments(array):
    """The numpy oracle for the builder's running statistics: per-channel
    pooled mean and *unbiased* (ddof=1) variance of an (N, C, h, w)
    array, computed in float64 (the stored latents are float32 and
    upcast exactly).

    ``RunningStats.running_mean`` / ``running_var`` must equal this to
    ~1e-9 relative - that is the contract the stats files promise
    downstream normalisation.
    """
    x = np.asarray(array, dtype=np.float64)
    return x.mean(axis=(0, 2, 3)), x.var(axis=(0, 2, 3), ddof=1)


def find_template(templates, barra2_var):
    """Return the (era5_path_template, level, barra2_path_template) tuple
    whose BARRA2 variable is ``barra2_var``."""
    matches = [t for t in templates
               if t[-1].split("/")[-1].split("_")[0] == barra2_var]
    assert len(matches) == 1, (
        f"expected exactly one template for {barra2_var!r}, got {len(matches)}")
    return matches[0]


def sample_query_time():
    """A query time covered by the synthetic tree (2022-01-01 01:00)."""
    return datetime(2022, 1, 1, 1, 0, 0)


# ---------------------------------------------------------------------------
# Ray cluster lifecycle helpers (tests/test_ray_lifecycle.py)
# ---------------------------------------------------------------------------

_FOREIGN_CLUSTER_CODE = """
import os
import ray

ray.init(num_cpus={num_cpus!r}, include_dashboard=False)
# VENDORED PATCH (ray-version compatibility): hardened ray builds expose
# RuntimeContext.get_session_name(); stock ray (e.g. 2.47, the ray of the
# barradiff venv) keeps the name on the driver's node object.  Without the
# fallback this process died with an AttributeError BEFORE printing the
# session line - every ForeignRayCluster-based test failed with a
# misleading "foreign cluster parent died early".
_session_getter = getattr(ray.get_runtime_context(), "get_session_name", None)
if _session_getter is not None:
    _session = _session_getter()
else:
    from ray._private import worker as _ray_worker
    _session = _ray_worker._global_node.session_name
print("STALE_CLUSTER session=" + _session, flush=True)
# Replace this process image with `sleep`: the pid (and therefore the
# parentage of the cluster's PR_SET_PDEATHSIG children) stays alive,
# but the python driver - and with it any finally/atexit ray.shutdown()
# - is gone.  The result is exactly the production "stale cluster":
# alive, discoverable by machine-wide ray discovery, owned by nobody.
os.execvp("sleep", ["sleep", "3600"])
"""


def _proc_cmdline(pids):
    out = {}
    import os
    for pid in pids:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                argv = [a for a in
                        fh.read().decode("ascii", "replace").split("\0")
                        if a]
            out[pid] = argv
        except (FileNotFoundError, ProcessLookupError, OSError):
            continue
    return out


def find_ray_processes():
    """All ray processes on this machine, keyed by pid.

    Returns ``{pid: argv_list}`` for every process whose executable is
    a ray binary (raylet / gcs_server / reaper / ...), whose argv is a
    ray python helper (default_worker.py, log_monitor.py, ...), or
    which carries a ray session dir (``ray/session_``) in its command
    line - the same markers the entrypoint's teardown guard and the
    driver's TDB_DEBUG_RAY scan use.
    """
    import os
    pids = [p for p in os.listdir("/proc") if p.isdigit()]
    out = {}
    for pid, argv in _proc_cmdline(pids).items():
        if not argv:
            continue
        exe = os.path.basename(argv[0])
        joined = " ".join(argv)
        if ("raylet" in exe or "gcs_server" in exe or "reaper" in exe
                or "/default_worker.py" in joined
                or "/log_monitor.py" in joined
                or "/autoscaler/_private/monitor.py" in joined
                or "ray/session_" in joined):
            out[pid] = argv
    return out


def find_session_pids(session_name):
    """The pids of every process belonging to one ray session."""
    return {pid for pid, argv in find_ray_processes().items()
            if session_name in " ".join(argv)}


class ForeignRayCluster:
    """A real ray cluster whose driver has been exec'd away.

    The production precursor of the multi-seed unclean-shutdown crash:
    a cluster with no owning driver and no pending shutdown, that ray's
    legacy machine-wide discovery (ray.init(address="auto")) will find
    and attach to.  Use as a context manager; on exit the parent is
    SIGKILLed, whose PR_SET_PDEATHSIG cascade tears the cluster down.

    Attributes (available once __enter__ returned):
        session_name: the cluster's ray session dir name
        gcs_address:  the GCS host:port (from the raylet's cmdline)
        pid:          the parent pid (the exec'd-`sleep` process)
    """

    def __init__(self, num_cpus=2):
        self.num_cpus = num_cpus
        self._proc = None
        self.session_name = None
        self.gcs_address = None
        self.pid = None

    def __enter__(self):
        import os
        import subprocess
        import sys
        import time

        code = _FOREIGN_CLUSTER_CODE.format(num_cpus=self.num_cpus)
        self._proc = subprocess.Popen(
            [sys.executable, "-u", "-c", code],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            line = self._proc.stdout.readline()
            if line.startswith("STALE_CLUSTER"):
                self.session_name = line.strip().split("session=")[1]
                break
            if self._proc.poll() is not None:
                raise RuntimeError(
                    "foreign cluster parent died early:\n"
                    + self._proc.stdout.read())
        else:
            raise RuntimeError("foreign cluster never came up")
        self.pid = self._proc.pid
        # the GCS address from THIS cluster's raylet (match the session
        # name in its command line: other raylets of other clusters -
        # e.g. a leaked one from a crashed earlier test - must not be
        # picked up)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            for pid, argv in find_ray_processes().items():
                if "raylet" in os.path.basename(argv[0]) \
                        and self.session_name in " ".join(argv) \
                        and any(a.startswith("--gcs-address=")
                                for a in argv):
                    self.gcs_address = next(
                        a for a in argv
                        if a.startswith("--gcs-address="))
                    self.gcs_address = self.gcs_address.split("=", 1)[1]
                    return self
            time.sleep(0.2)
        raise RuntimeError("foreign cluster raylet never became visible")

    def alive(self):
        return self._proc is not None and self._proc.poll() is None

    def kill(self):
        """SIGKILL the parent - the fate-sharing cascade kills the
        whole cluster (GCS, raylet, workers)."""
        import os
        import signal
        if self._proc is not None and self._proc.poll() is None:
            os.kill(self.pid, signal.SIGKILL)

    def __exit__(self, *exc):
        self.kill()
        if self._proc is not None:
            try:
                self._proc.wait(timeout=15)
            except Exception:
                self._proc.kill()
        return False
