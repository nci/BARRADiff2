"""Build a sharded (input-latents, target-latents) training set with ray.

For one BARRA2 variable (``--var``), sample random ``(time, crop)``
training tasks, load the full AUST-04 domain once per task (the whole
region is loaded to avoid the tiling artifacts a per-crop cv2.resize
would introduce), crop the ``patch_size x patch_size`` window, encode

    input  = concat(latent(era5 var), latent(orog), latent(sftlf))
    target = latent(barra2 var)

through the causal optimal-codec + Qwen-Image-2.1-VAE pipeline (see
:mod:`training_data_builder.latent_encoding`; 3 x 64 = 192 input latent
channels, 64 target latent channels, 16x spatial compression), and shard
the latents into a zarr store:

    <output-root>/data/<var>/input   (total_samples, 192, patch/16, patch/16)
    <output-root>/data/<var>/target  (total_samples,  64, patch/16, patch/16)

    plus the per-variable *running statistics* of everything written so
    far (pooled per-channel mean / unbiased variance of the stored
    latents; :class:`RunningStats`):

    <output-root>/stats/<var>_inp.pt  state dict of the input stats
    <output-root>/stats/<var>_tgt.pt  state dict of the target stats

    The parallelisation follows the ray actor pattern: one ``VaeWorker``
    actor per cluster CPU (each loads the VAE checkpoint once), a
    submit/``ray.wait`` pipeline with in-flight windowing, per-task retry
    (<= 30 attempts), NaN re-sampling, and a JSON task checkpoint for
    resume.  The runtime environment ships the repository to the workers
    with large/irrelevant directories excluded (ray serialises everything
    under ``working_dir`` - .git/.venv/__pycache__ must never travel).

Removed relative to the original template build script (by design):

* the ``stabilityai/sdxl-vae`` AutoencoderKL (diffusers/HuggingFace):
  replaced by the vendored Qwen-Image-2.1 VAE + optimal codec;
* the text ``var_embedder`` (no transformer consumes it here).

The template's running statistics are kept, but re-implemented (its
``torch.nn.BatchNorm2d(z_channels, affine=False, track_running_stats=True)``
is buggy four ways, all measured):

* default ``momentum=0.1`` makes the buffers an exponentially-decaying
  average of *recent* batches seeded with (mean 0, var 1) - not the
  statistics of the dataset built so far (after 10 samples 35% of the
  "mean" is still the init value: 64.7 reported vs 99.5 true on a
  N(100, 10) stream), and a resume that adds a few samples lets the new
  samples swamp the loaded history;
* even in cumulative mode (``momentum=None``) BatchNorm's running
  variance is the average of the *per-batch* variances, which excludes
  the between-sample variance - not the pooled dataset variance
  (102.49 vs 102.32 measured on a synthetic stream);
* one ``z_channels`` for both sides (here: 192 input channels vs 64
  target channels) and a 4D-only (N, C, H, W) input contract, while
  this pipeline's worker payloads are 5D (N, C, 1, h, w).

:class:`RunningStats` fixes all four: it pools every value of every
accepted sample (Welford merge, float64) and the driver feeds it exactly
the (C, h, w) arrays it writes to the zarr store.  The ``.pt`` files are
treated as *derived* state: at startup the driver reconciles their sample
count against the JSON task checkpoint (and the store's row count) and
rebuilds them from the stored latents whenever they disagree - a torn,
stale or missing file self-heals instead of silently misdescribing the
dataset.  :meth:`RunningStats.merge` / :func:`merge_running_stats`
extend the same exact pooling across accumulators: the sharded
entrypoint folds the per-shard stats of all its shards into one
dataset-wide state
(:mod:`training_data_builder.merge_shard_stats`).

Environment switches
--------------------
TDB_USE_TINY_VAE=1    build with a seeded random-weight VAE instead of
                      the 1.35 GB checkpoint (smoke tests; 2x spatial
                      compression instead of 16x).
TDB_* dataset roots   forwarded to the workers (synthetic-data tests).
TDB_DEBUG_RAY=1       log the ray cluster lifecycle (discovery state
                      before init, attach decision, post-init identity,
                      shutdown timing and the process scan that
                      verifies the teardown) - the instrumentation used
                      to diagnose the multi-seed unclean-shutdown
                      crash.
RAY_ADDRESS           the ONLY way to make the builder attach to an
                      existing cluster (an explicit host:port, or
                      "auto" for ray's legacy machine-wide discovery,
                      warning included).  Otherwise the builder
                      attaches to a LIVE `ray start` cluster (the
                      ray_current_cluster file; a stale file of a dead
                      cluster is deleted) and starts its OWN local
                      cluster in every other case - never to a
                      discovery-scan hit, because in the sharded
                      entrypoint (one builder process per seed) that
                      scan finds the PREVIOUS seed's still-tearing-
                      down cluster: the run then belongs to a foreign,
                      half-dead cluster that is never shut down, and
                      dies with it mid-build ("the object's owner has
                      exited" / "Failed to connect to GCS within 60
                      seconds ... The program will terminate").  See
                      :func:`resolve_attach_address`.

Cluster lifecycle contract
--------------------------
When the builder starts its own cluster (the default), it tears it
down on every exit path - success, task-abort, driver exception -
with ``ray.shutdown(wait_for_processes=True)`` (bounded in ray: a
process that survives SIGKILL is logged and abandoned after 30 s,
then collected by the kernel when this process exits), kills its VAE
actors before the disconnect, and verifies by process scan that no
ray process is left - a non-empty scan is logged loudly, because the
next builder run must start from a clean slate.  When it attaches to
a user-provided cluster, it kills its own actors on exit and
disconnects without touching the cluster.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import zarr

# ray's uv-run integration (RAY_ENABLE_UV_RUN_RUNTIME_ENV, default ON):
# when the driver runs under `uv run`, ray rewrites the workers'
# py_executable to `uv run ... python` and runs them with cwd = the
# extracted working_dir.  With this project's *shared symlinked* venv
# (.venv -> /scratch/z00/jxg900/unitok_tokenizer/.venv) that uv run
# resolves a project environment relative to the extraction dir, ignores
# $VIRTUAL_ENV, and every worker dies at `import ray`
# (ModuleNotFoundError; measured on ray 2.59 + uv 0.12).  The venv lives
# on a filesystem shared with the workers, so the correct worker
# interpreter is the driver's own sys.executable - disable the uv-run
# replication.  MUST be set before `import ray` (ray_constants reads it
# at import time).
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

import ray  # noqa: E402

from . import training_data  # noqa: E402
from .latent_encoding import (  # noqa: E402
    DEFAULT_CHANNEL_MODE, DEFAULT_PATCH_SIZE, SPATIAL_COMPRESSION,
    encode_training_sample, validate_patch_size,
)
from .sampler import TrainingSampler  # noqa: E402

#: Latent channels of the Qwen-Image-2.1 VAE per encoded field (64 for
#: both the released checkpoint and the tiny test VAE).
QWEN_LATENT_CHANNELS = 64

#: Input latents = variable + orog + sftlf (concat along channel axis).
INPUT_LATENT_FIELDS = ("input", "input_orog", "input_sftlf")

#: Maximum per-task attempts before the build aborts (mirrors the
#: original template).
MAX_TASK_ATTEMPTS = 30


def get_logger(name):
    logger_name = f"_logger_{name}"
    if logger_name in sys.modules:
        return sys.modules[logger_name]

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    # create formatter
    fmt = "[%(asctime)s %(filename)s %(lineno)d %(levelname)s]: %(message)s"
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(
        logging.Formatter(fmt=fmt, datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(console_handler)

    sys.modules[logger_name] = logger
    return logger


# ---------------------------------------------------------------------------
# Optional ray lifecycle instrumentation (TDB_DEBUG_RAY=1)
# ---------------------------------------------------------------------------


def _ray_debug_enabled() -> bool:
    return os.environ.get("TDB_DEBUG_RAY", "") == "1"


def _ray_debug(msg) -> None:
    """Print a ray-lifecycle debug line to stdout (no logger: must work
    even before/after the ray bits are torn down).  Inert - and
    ZERO-COST - unless TDB_DEBUG_RAY=1 is exported: ``msg`` may be a
    callable, in which case it is evaluated only when enabled (the
    cluster-process scans must not run on production builds)."""
    if not _ray_debug_enabled():
        return
    if callable(msg):
        try:
            msg = msg()
        except Exception as exc:  # instrumentation must never break the build
            msg = f"(instrumentation error: {exc!r})"
    print(f"[TDB_DEBUG_RAY] {msg}", flush=True)


def _ray_session_name():
    """The current cluster's session name, across ray builds.

    VENDORED PATCH (ray-version compatibility): hardened ray builds
    expose ``RuntimeContext.get_session_name()``; stock ray (e.g. 2.47,
    the ray of the barradiff venv) has no session accessor on the
    RuntimeContext - there the driver's own node object carries the
    name (``ray._private.worker._global_node.session_name``, set for
    both a locally-started and an attached cluster).  Without this
    fallback the TDB_DEBUG_RAY identity line - the instrumentation the
    multi-seed unclean-shutdown crash was diagnosed with, and the
    string the ray-lifecycle tests grep for - silently degrades to
    "(instrumentation error: AttributeError)".
    """
    ctx = ray.get_runtime_context()
    getter = getattr(ctx, "get_session_name", None)
    if getter is not None:
        return getter()
    from ray._private import worker as ray_worker
    return ray_worker._global_node.session_name


def _list_ray_processes():
    """The processes ray's own `address="auto"` discovery would see.

    Mirrors ``ray._private.services.find_gcs_addresses()`` (a system-wide
    psutil scan for live *raylet* processes, used by ``ray.init`` to
    decide whether to attach to an existing cluster) plus the other
    ray process types (GCS server, reaper, workers) so a post-shutdown
    scan shows exactly what is still alive and in which state (R/S/D/Z).
    Returns a list of (pid, ppid, state, short-cmdline) tuples.
    """
    try:
        import psutil
    except ImportError:  # pragma: no cover - psutil ships with ray
        return []
    out = []
    me = os.getpid()
    for proc in psutil.process_iter(["pid", "ppid", "status", "cmdline"]):
        try:
            if proc.info["pid"] == me:
                continue
            cmdline = proc.info["cmdline"] or []
            exe = os.path.basename(cmdline[0]) if cmdline else ""
            joined = " ".join(cmdline)
            if ("raylet" in exe or "gcs_server" in exe
                    or "default_worker" in joined or "io_worker" in joined
                    or "reaper" in exe):
                out.append((proc.info["pid"], proc.info["ppid"],
                            proc.info["status"],
                            joined[:160].replace("\n", " ")))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def _ray_discovery_state(ray_temp_dir=None) -> str:
    """What ray.init(address='auto') would use to find an existing
    cluster: the system-wide psutil raylet scan and the
    ray_current_cluster file.

    VENDORED PATCH (ray-version compatibility): only newer ray builds
    wrap ``find_gcs_addresses`` in ``functools.lru_cache`` (ray >= 2.5x
    hardened builds); stock ray (e.g. 2.47, the ray of the barradiff
    venv) has no ``cache_clear`` attribute and the debug probe would
    crash with AttributeError under TDB_DEBUG_RAY=1 - the very
    instrumentation the multi-seed crash was diagnosed with.  The probe
    is guarded so it works on both.
    """
    from ray._private import services
    from ray._private import utils as ray_utils
    if hasattr(services.find_gcs_addresses, "cache_clear"):
        services.find_gcs_addresses.cache_clear()
    return (f"raylet_scan={sorted(services.find_gcs_addresses())} "
            f"ray_current_cluster="
            f"{ray_utils.read_ray_address(ray_temp_dir)!r} "
            f"RAY_ADDRESS={os.environ.get('RAY_ADDRESS')!r}")


# ---------------------------------------------------------------------------
# The cluster-ownership policy (the multi-seed unclean-shutdown crash)
# ---------------------------------------------------------------------------


def _address_reachable(address, timeout=2.0) -> bool:
    """Cheap TCP probe: True when something listens at ``host:port``.

    Used to distinguish a LIVE cluster from stale metadata before the
    driver trusts an address (a 2 s connect probe costs nothing next to
    a multi-hour build, and never attaches to a dead GCS port).
    """
    import socket
    try:
        host, port = str(address).rsplit(":", 1)
        port = int(port)
    except ValueError:
        return False
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def resolve_attach_address(logger=None, ray_temp_dir=None):
    """Decide which cluster (if any) this driver should ATTACH to.

    Returns an address to pass to ``ray.init(address=...)`` - a
    ``host:port`` string, or ``"auto"`` when the user explicitly opted
    into ray's legacy discovery - or ``None`` when the driver must
    start and OWN a fresh local cluster (which it then tears down
    itself, verified - see the finally block of
    :func:`build_training_set`).

    Why NOT ``ray.init(address="auto")`` unconditionally (the template's
    behaviour):  ``"auto"`` resolves an existing cluster by scanning
    EVERY process on the machine (psutil) for a live *raylet* and
    connecting to the GCS address in its command line.  The sharded
    entrypoint runs the builder once per seed, each in its own process,
    so that scan can find the PREVIOUS seed's cluster while it is still
    tearing down (a non-waiting ``ray.shutdown()`` returns before the
    processes are gone, and a process stuck in an uninterruptible
    syscall - e.g. the GCS's RocksDB fsync on slow storage - survives
    even SIGKILL for a while).  A builder that attaches to such a
    foreign, half-dead cluster (1) does not own it, so it never shuts
    it down, and (2) loses its whole build the moment the foreign
    cluster finishes dying: its in-flight actor results become
    unresolvable ("the object's owner has exited" / "Failed to connect
    to GCS within 60 seconds ... The program will terminate") and the
    process is killed out from under the driver.  That is the
    multi-seed crash this function removes: the driver attaches only
    to a cluster the USER explicitly pointed it at, never to a
    discovery-scan hit.

    Resolution order:

    1. ``$RAY_ADDRESS`` set (non-empty, ``!= "auto"``): attach to
       exactly that address (client token auth is prepared first -
       see :func:`_prepare_client_auth_for_attach`).  A dead address,
       or a token mismatch, then fails loudly at ``ray.init`` - the
       user asked for that cluster, and silently building on a local
       one instead would be worse.
    2. ``$RAY_ADDRESS=auto``: passed through (the user explicitly
       opted into the legacy discovery semantics, warning included).
    3. A ``ray_current_cluster`` file - written ONLY by ``ray start``,
       never by ``ray.init`` - pointing at a LIVE address: attach to
       that ``ray start`` cluster (the intended shared-cluster case,
       with the same client token preparation).  A file pointing at a
       dead address is stale metadata of a cluster that is gone: it is
       deleted (self-heal) and a fresh local cluster is started.
    4. Otherwise ``None``: start a local cluster owned by this driver.
       In particular, NO live raylet found by the system-wide scan
       (a previous seed's teardown tail, another job on a shared dev
       machine) is an attach candidate.

    Args:
        logger: optional logger for the attach decision (defaults to
            the driver's logger at the call site).
        ray_temp_dir: the ray temp dir holding ``ray_current_cluster``
            (default: ray's own, ``$TMPDIR/ray``); overridable for
            tests.
    """
    addr = (os.environ.get("RAY_ADDRESS") or "").strip()
    if addr:
        if addr == "auto" and logger is not None:
            logger.warning(
                "RAY_ADDRESS=auto: attaching to whichever cluster ray "
                "discovers by scanning the machine's raylet processes; a "
                "stale cluster of a previous, uncleanly shut-down run can "
                "be picked up (see resolve_attach_address)")
        return addr
    # VENDORED PATCH (ray-version compatibility): the hardened ray build
    # this builder was developed against exposes the ray_current_cluster
    # file helpers on ray._common.utils; stock ray (e.g. 2.47, the ray of
    # the barradiff venv) keeps them in ray._private.utils (its
    # ray._common.utils predates the helpers and would raise
    # AttributeError - breaking the stale-file SELF-HEAL, i.e. exactly
    # the clause that keeps the next builder run from re-probing a dead
    # `ray start` address forever).  Resolve the deleter across builds.
    reset_ray_address = None
    try:
        from ray._common import utils as ray_common_utils
        reset_ray_address = getattr(ray_common_utils, "reset_ray_address",
                                    None)
    except ImportError:
        pass
    if reset_ray_address is None:
        from ray._private import utils as ray_private_utils
        reset_ray_address = ray_private_utils.reset_ray_address

    from ray._private import utils as ray_utils
    file_addr = (ray_utils.read_ray_address(ray_temp_dir) or "").strip()
    if file_addr:
        if _address_reachable(file_addr):
            if logger is not None:
                logger.info(f"attaching to the `ray start` cluster at "
                            f"{file_addr}")
            return file_addr
        # stale metadata: the cluster the file names is gone
        if logger is not None:
            logger.warning(
                f"ray_current_cluster file names {file_addr!r} but "
                f"nothing listens there (a dead `ray start` cluster); "
                f"deleting the stale file and starting a fresh local "
                f"cluster")
        reset_ray_address(ray_temp_dir)
    return None


def _prepare_client_auth_for_attach() -> None:
    """Client-side token auth for an EXPLICIT attach address.

    This ray build ships token-authentication hardening: a NEW local
    cluster enables token auth by default (the token is the per-user
    file ``~/.ray/auth_token``), and a client connecting to an existing
    cluster enables token auth automatically ONLY for
    ``address in (None, "auto")`` - an explicit address (a
    ``RAY_ADDRESS=host:port`` or the ray_current_cluster file of a
    ``ray start``) never auto-enables it (ray/_private/worker.py:
    "Only a local cluster found automatically auto-enables auth; an
    explicit address (argument or RAY_ADDRESS) never does.").  A
    connect without the client token then fails with
    ``AuthenticationError: InvalidAuthToken`` even though the token
    file exists (measured).  This mirrors the build's own auto-attach
    behaviour for the explicit case: when RAY_AUTH_MODE is unset and a
    token is available, enable token mode in-process before
    ``ray.init``.  A user-set RAY_AUTH_MODE is always respected as-is
    (and an explicit "token" without a token file fails loudly in
    ``ray.init``, as intended).  Inert on ray builds without the
    authentication package.
    """
    try:
        from ray._private.authentication import (
            authentication_token_setup as _ats)
    except ImportError:  # stock ray: no client-side token auth
        return
    _ats.maybe_enable_token_auth_if_token_available(warn_if_disabled=False)


def _kill_worker_actors(workers, logger=None) -> None:
    """Terminate the VAE actors this driver created, before disconnect.

    * Owned local cluster: the actors would die with the cluster
      anyway, but killing them first releases their CPUs in the GCS
      and lets the GCS/raylet exit with a consistent state (faster,
      cleaner teardown).
    * Attached external cluster (``RAY_ADDRESS`` / ``ray start``): the
      cluster OUTLIVES this driver - without an explicit kill the
      actors keep holding one CPU and their worker memory each until
      the GCS notices the driver is dead and reaps them (owner-death
      detection is heartbeat-based and takes at least tens of
      seconds), and any driver that attaches in between would see the
      stale CPUs still allocated.

    Best-effort: a cluster that is already dying cannot answer the
    kill; the teardown (or the GCS's owner-death reaping) collects the
    actors then, and the build's result must not depend on it.
    """
    for actor in workers:
        try:
            ray.kill(actor, no_restart=True)
        except Exception as exc:
            if logger is not None:
                logger.info(f"ray.kill of a VAE worker failed ({exc!r}); "
                            f"the cluster teardown will collect it")


def _shutdown_ray_waiting(logger=None) -> None:
    """Shut down an OWNED cluster and wait for its processes when the
    installed ray build can.

    Hardened ray builds (what this builder was developed against) accept
    ``ray.shutdown(wait_for_processes=True)``: SIGTERM/SIGKILL and then
    *block* until every cluster process has actually exited - the
    serialisation guarantee the next builder run's discovery relies on
    (see :func:`resolve_attach_address`).  Stock ray (e.g. 2.47, the ray
    of the barradiff venv) has no ``wait_for_processes`` parameter: its
    ``ray.shutdown()`` SIGTERMs (1 s grace), SIGKILLs and returns
    without reaping the processes.

    VENDORED PATCH (ray-version compatibility).  Calling the hardened
    signature unconditionally would raise ``TypeError`` *inside the
    driver's finally block*, which (a) MASKS the build's original
    exception on every abort path and (b) leaves the cluster half torn
    down - strictly worse than either shutdown.  The fallback keeps the
    teardown contract on every ray build: the post-shutdown process
    scan below (plus the entrypoint's between-seeds guard on stock ray)
    still verifies/reaps what the non-waiting shutdown left behind.
    """
    try:
        ray.shutdown(wait_for_processes=True)
    except TypeError:
        if logger is not None:
            logger.info("this ray build has no wait_for_processes; "
                        "falling back to a plain ray.shutdown() (the "
                        "post-shutdown process scan and the entrypoint's "
                        "between-seeds guard provide the wait)")
        ray.shutdown()


# ---------------------------------------------------------------------------
# The zarr schema
# ---------------------------------------------------------------------------


def init_schema(output_path, num_samples, input_z_channels,
                target_z_channels, H, W, attrs=None):
    """Create (or open and resize) the latent zarr schema.

    Layout per sample (the VAE's singleton frame axis is squeezed at the
    write site): ``input`` (num_samples, input_z_channels, H, W),
    ``target`` (num_samples, target_z_channels, H, W); chunks are whole
    samples; unwritten samples read as NaN (resume visibility).
    """
    if not os.path.exists(output_path):
        root = zarr.open(output_path, "w")
    else:
        root = zarr.open(output_path, "a")

    if not os.path.exists(os.path.join(output_path, "input")):
        root.create("input",
                    shape=(num_samples, input_z_channels, H, W),
                    chunks=(1, input_z_channels, H, W),
                    fill_value=np.nan,
                    dtype=np.float32)
    else:
        root["input"].resize(num_samples, input_z_channels, H, W)

    if not os.path.exists(os.path.join(output_path, "target")):
        root.create("target",
                    shape=(num_samples, target_z_channels, H, W),
                    chunks=(1, target_z_channels, H, W),
                    fill_value=np.nan,
                    dtype=np.float32)
    else:
        root["target"].resize(num_samples, target_z_channels, H, W)

    if attrs:
        root.attrs.update(attrs)
    return root


# ---------------------------------------------------------------------------
# Running statistics of the accumulated latents (resume-safe)
# ---------------------------------------------------------------------------


class RunningStats(torch.nn.Module):
    """Pooled per-channel running mean/variance of the stored latents.

    ``running_mean[c]`` / ``running_var[c]`` are the mean and the
    *unbiased* (ddof=1) variance of channel ``c`` over every value of
    every sample folded in so far - i.e. exactly what a two-pass
    ``np.mean(x, axis=(0, 2, 3))`` / ``np.var(x, axis=(0, 2, 3),
    ddof=1)`` over the accumulated (N, C, h, w) array computes.  This is
    the contract downstream normalisation needs (the stats must describe
    the whole dataset, not recent batches), and it is what the original
    template's BatchNorm-based code *intended* but did not deliver (see
    the module docstring for the four measured defects).

    Accumulation is the Chan et al. parallel-merge form of Welford's
    algorithm in float64 (the float32 latents upcast exactly; the
    disagreement with a float64 numpy oracle is ~1e-12 relative), so the
    result is independent of how the samples are chunked into
    :meth:`update` calls and survives resume bit-comparably: the state
    dict is a plain :class:`torch.nn.Module` state dict persisted with
    :func:`save_running_stats`.

    State dict buffers
    ------------------
    running_mean        (C,) float64 pooled means
    running_var         (C,) float64 pooled unbiased variances
    num_batches_tracked int64 scalar: number of *samples* folded in
                        (one per accepted zarr row; doubles as the resume
                        ledger the driver reconciles against the JSON
                        task checkpoint)
    num_values_tracked  int64 scalar: number of values per channel
    """

    def __init__(self, num_channels: int):
        super().__init__()
        num_channels = int(num_channels)
        if num_channels <= 0:
            raise ValueError(
                f"num_channels must be positive, got {num_channels}")
        self.num_channels = num_channels
        self.register_buffer(
            "running_mean", torch.zeros(num_channels, dtype=torch.float64))
        self.register_buffer(
            "running_var", torch.zeros(num_channels, dtype=torch.float64))
        self.register_buffer(
            "num_batches_tracked", torch.zeros((), dtype=torch.int64))
        self.register_buffer(
            "num_values_tracked", torch.zeros((), dtype=torch.int64))

    @property
    def running_std(self) -> torch.Tensor:
        """Per-channel pooled standard deviation (sqrt of the variance)."""
        return self.running_var.clamp(min=0).sqrt()

    def reset(self) -> None:
        """Zero every buffer (used by the rebuild-from-store path)."""
        self.running_mean.zero_()
        self.running_var.zero_()
        self.num_batches_tracked.zero_()
        self.num_values_tracked.zero_()

    def update(self, sample) -> None:
        """Fold one latent sample (or a batch of them) into the stats.

        ``sample`` is a float32/float64 array/tensor of shape (C, H, W)
        or (N, C, H, W), all finite - exactly the arrays the driver
        writes to the zarr slots (the worker payloads are 5D
        (N, C, 1, h, w); the batch and singleton frame axes are squeezed
        at the call site, as the zarr write does).  Each batch element
        counts as one tracked sample.

        Raises
        ------
        ValueError
            On a wrong rank (including the raw 5D worker payload), a
            wrong channel count (input 192 vs target 64 must never be
            interchangeable - the template's single ``z_channels``
            cannot express this), an empty array, or non-finite values
            (the stats must only ever describe accepted, NaN-checked
            samples; a single NaN poisons mean and variance of its
            channel).
        TypeError
            On a non-floating dtype (an integer latent array means a
            plumbing bug upstream; averaging it silently would mask it).
        """
        if isinstance(sample, torch.Tensor):
            x = sample.detach().to("cpu")
        else:
            x = torch.as_tensor(np.asarray(sample))
        if x.dim() == 3:
            x = x.unsqueeze(0)
        if x.dim() != 4:
            raise ValueError(
                f"latent sample must be (C, H, W) or (N, C, H, W), got "
                f"shape {tuple(x.shape)} (the worker payload is "
                f"(N, C, 1, H, W); squeeze the batch and frame axes at "
                f"the call site, as the zarr write does)")
        if x.shape[1] != self.num_channels:
            raise ValueError(
                f"latent sample has {x.shape[1]} channels, expected "
                f"{self.num_channels} (input latents have 3*64=192 "
                f"channels, target latents 64)")
        if not x.is_floating_point():
            raise TypeError(
                f"latent sample must have a floating dtype, got "
                f"{x.dtype}")
        if x.numel() == 0:
            raise ValueError("latent sample is empty")
        if not torch.isfinite(x).all():
            raise ValueError(
                "latent sample contains non-finite values; the running "
                "statistics must only describe accepted (finite) samples")

        # per channel: fold the k = N*H*W values of this call in as one
        # Welford chunk (merge formulas preserve the pooled moments for
        # any chunking, so per-sample and batched feeds agree exactly).
        vals = (x.to(torch.float64).movedim(1, 0)
                .reshape(self.num_channels, -1))
        k = vals.shape[-1]
        chunk_mean = vals.mean(dim=1)
        chunk_m2 = (vals - chunk_mean.unsqueeze(1)).pow(2).sum(dim=1)

        n = int(self.num_values_tracked.item())
        total = n + k
        delta = chunk_mean - self.running_mean
        new_mean = self.running_mean + delta * (k / total)
        # unbiased variance -> raw sum of squared deviations
        m2 = self.running_var * max(n - 1, 0)
        new_m2 = m2 + chunk_m2 + delta.pow(2) * (n * k / total)

        self.running_mean.copy_(new_mean)
        if total >= 2:
            self.running_var.copy_(new_m2 / (total - 1))
        else:
            self.running_var.zero_()   # a single value: variance defined 0
        self.num_batches_tracked += x.shape[0]
        self.num_values_tracked += k

    def merge(self, other: "RunningStats") -> "RunningStats":
        """Merge two accumulators into a fresh one (Chan et al. 1979).

        Computes the pooled mean / unbiased variance of the UNION of
        both accumulated value sets from the ``(n, mean, m2)`` state
        alone - no raw data needed.  This is the same parallel-merge
        identity :meth:`update` applies to one chunk, applied to two
        *accumulated* states, so pooling is exact to float64 rounding
        and independent of chunking, order and grouping (tested).  The
        sharded entrypoint uses it to fold the per-shard ``.pt`` files
        into one dataset-wide state
        (``training_data_builder.merge_shard_stats``): the merged
        buffers equal a two-pass numpy mean / ddof=1 variance over all
        shards' stored latents, which is exactly the contract the
        per-shard stats promise - extended across shards.

        Neither operand is mutated (the result is always a NEW
        accumulator), so merging the same inputs twice yields the same
        state and the caller's accumulators stay reusable.

        An empty operand (``num_values_tracked == 0``) is an identity:
        the result equals the other operand.  Two empty operands yield
        a fresh zeroed accumulator (never a division by zero).

        Raises
        ------
        ValueError
            On a channel-count mismatch (input 192 vs target 64 must
            never be interchangeable - the same contract as
            :meth:`update`) or on non-finite buffers in either
            operand: a corrupt state dict must never silently poison
            the pooled result, because NaN propagates through every
            later merge and every downstream normalisation.
        """
        if not isinstance(other, RunningStats):
            raise TypeError(
                f"can only merge another RunningStats, got "
                f"{type(other).__name__}")
        if other.num_channels != self.num_channels:
            raise ValueError(
                f"cannot merge running stats with {other.num_channels} "
                f"channels into {self.num_channels} channels (input "
                f"latents have 3*64=192 channels, target latents 64; "
                f"the sides must never be interchangeable)")
        for label, stats in (("self", self), ("other", other)):
            if not (torch.isfinite(stats.running_mean).all()
                    and torch.isfinite(stats.running_var).all()):
                raise ValueError(
                    f"running stats operand '{label}' carries non-finite "
                    f"mean/variance buffers; refusing to merge a corrupt "
                    f"state (a single NaN poisons every later merge)")

        n_a = int(self.num_values_tracked.item())
        n_b = int(other.num_values_tracked.item())
        total = n_a + n_b

        merged = RunningStats(self.num_channels)
        merged.num_batches_tracked.copy_(
            self.num_batches_tracked + other.num_batches_tracked)
        merged.num_values_tracked.fill_(total)
        if total == 0:
            return merged          # both empty: a fresh accumulator

        # unbiased variance -> raw sum of squared deviations, then the
        # Chan et al. combine (identical to update()'s chunk merge)
        delta = other.running_mean - self.running_mean
        merged.running_mean.copy_(
            self.running_mean + delta * (n_b / total))
        m2 = (self.running_var * max(n_a - 1, 0)
              + other.running_var * max(n_b - 1, 0)
              + delta.pow(2) * (n_a * n_b / total))
        if total >= 2:
            merged.running_var.copy_(m2 / (total - 1))
        else:
            merged.running_var.zero_()   # a single value: variance 0
        return merged


def save_running_stats(stats: RunningStats, path) -> None:
    """Persist a state dict atomically (write to a tmp file, replace).

    ``torch.save`` straight onto the destination leaves a *torn* pickle
    when the process dies mid-write, and the next resume would crash in
    ``torch.load`` (or, worse, silently load stale stats).  ``os.replace``
    is atomic on POSIX, so a crash can only ever leave the previous good
    file - which the driver's startup reconciliation then heals from the
    stored latents.
    """
    path = str(path)
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(stats.state_dict(), tmp)
    os.replace(tmp, path)


def load_running_stats(path, num_channels: int,
                       logger=None) -> RunningStats:
    """Load the running stats of ``num_channels`` channels from ``path``.

    Returns a fresh (zeroed) :class:`RunningStats` when the file is
    absent or unreadable (a torn save self-heals: the driver reconciles
    the sample count against the task checkpoint and rebuilds from the
    stored latents, so a fresh accumulator is never silently wrong).

    A *loadable* state dict with the wrong channel count raises
    :class:`RuntimeError` (via ``load_state_dict``): that is a schema
    mismatch (e.g. input 192 fed a 64-channel accumulator) and must
    never silently misalign channel statistics.
    """
    if logger is None:
        logger = get_logger("build_training_set")
    stats = RunningStats(num_channels)
    if not os.path.exists(path):
        return stats
    try:
        state = torch.load(path, weights_only=True, map_location="cpu")
    except Exception as exc:
        logger.warning(
            f"running stats file {path} is unreadable ({exc!r}); it will "
            f"be rebuilt from the stored latents")
        return stats
    stats.load_state_dict(state, strict=True)
    return stats


def merge_running_stats(stats_list) -> RunningStats:
    """Merge a non-empty sequence of accumulators into one fresh state.

    A pairwise reduction over :meth:`RunningStats.merge`, starting from
    a fresh accumulator so the result is always a NEW object whatever
    the inputs (the shard-stats merger loads its operands from files
    and must be able to merge the same files twice with identical
    results).  Exact to float64 rounding and order-independent (the
    merge identity is commutative/associative up to rounding), so the
    shard order a caller passes in cannot change the pooled statistics.

    Raises
    ------
    ValueError
        On an empty sequence: "nothing to merge" is a caller bug (the
        entrypoint validates at least one shard seed) and must not
        quietly yield a zeroed state that describes no data.
    """
    accumulators = list(stats_list)
    if not accumulators:
        raise ValueError(
            "merge_running_stats: need at least one accumulator to merge")
    merged = RunningStats(accumulators[0].num_channels)
    for stats in accumulators:
        merged = merged.merge(stats)
    return merged


def rebuild_running_stats_from_store(output_path, input_stats: RunningStats,
                                     target_stats: RunningStats):
    """Recompute both accumulators from the latents actually in the store.

    The zarr rows are the ground truth; the JSON checkpoint and the .pt
    stats are derived state that a crash can leave stale by one sample.
    This replays every *written* row (both input and target fully
    finite; unwritten slots read as the schema's NaN fill value) into
    fresh accumulators, in store order.

    Returns the sorted list of written sample indices (rows where both
    sides are finite).  Rows with exactly one finite side - a crash
    between the input and the target zarr write - count as unwritten:
    their task is not checkpointed and re-runs on resume.

    Raises
    ------
    RuntimeError
        On a *partially written* row (mixed NaN and finite values inside
        one array): written rows are NaN-checked before they are stored,
        so a mixed row means the store is corrupt and must not be
        averaged silently.
    """
    input_stats.reset()
    target_stats.reset()
    written = []
    with zarr.open(str(output_path), "r") as ds:
        num_rows = ds["input"].shape[0]
        for i in range(num_rows):
            row_input = np.asarray(ds["input"][i])
            row_target = np.asarray(ds["target"][i])
            for name, row in (("input", row_input), ("target", row_target)):
                if np.isnan(row).any() and np.isfinite(row).any():
                    raise RuntimeError(
                        f"corrupt zarr store {output_path}: {name}[{i}] is "
                        f"partially written (mixed NaN and finite values); "
                        f"refusing to average a corrupt row")
            if np.isnan(row_input).any() or np.isnan(row_target).any():
                continue    # unwritten slot (or torn input/target pair)
            input_stats.update(row_input)
            target_stats.update(row_target)
            written.append(i)
    return written


# ---------------------------------------------------------------------------
# The VAE worker (a plain class; ray.remote is applied at the bottom so
# tests can instantiate it directly with an injected runner)
# ---------------------------------------------------------------------------


def make_vae_runner(channel_mode: str = DEFAULT_CHANNEL_MODE,
                    verbose: bool = True, device=None):
    """Build the runner the workers use.

    Production: the released Qwen-Image-2.1 checkpoint, auto device,
    ``rgb_opaque``.  ``TDB_USE_TINY_VAE=1`` swaps in a seeded
    random-weight VAE (2x compression) so the whole builder can be
    smoke-tested without the 1.35 GB weights.

    ``device`` (VENDORED ADDITION, default ``None`` = the runner's own
    auto-detection, unchanged) lets a caller pin the device - the
    inference entrypoint (generate_images.py) moves the VAE to the same
    device as the diffusion network instead of assuming the runner's
    autodetection agrees with it.  ``None`` keeps the historical
    behaviour bit-for-bit.
    """
    from optimal_codec_qwen_vae import QwenVAERunner

    if os.environ.get("TDB_USE_TINY_VAE", "") == "1":
        import torch

        from optimal_codec_qwen_vae.qwen_vae import (QwenImage21VAE,
                                                     QwenImage21VAEConfig)

        torch.manual_seed(0)
        cfg = QwenImage21VAEConfig(
            base_dim=16, decoder_base_dim=16, dim_mult=[2, 2],
            temperal_downsample=[False], scale_factor_spatial=2,
            scale_factor_temporal=1,
        )
        return QwenVAERunner(vae=QwenImage21VAE(cfg).eval(),
                             channel_mode=channel_mode,
                             expected_size=None, batch_size=2,
                             verbose=False, device=device)
    return QwenVAERunner(channel_mode=channel_mode,
                         expected_size=None, verbose=verbose, device=device)


def resolve_spatial_compression() -> int:
    """The spatial compression of the runner :func:`make_vae_runner`
    builds (16 for the released checkpoint, 2 in tiny-VAE test mode)."""
    if os.environ.get("TDB_USE_TINY_VAE", "") == "1":
        return 2
    return SPATIAL_COMPRESSION


class VaeWorker:
    """Loads the VAE once and encodes training tasks.

    Mirrors the original template's worker contract
    (``get_training_data(sample_idx, query_time, ww_start, hh_start,
    patch_size, file_template)``) with the SDXL VAE replaced by the
    causal codec + Qwen-Image-2.1-VAE latent encoding.
    """

    def __init__(self, channel_mode: str = DEFAULT_CHANNEL_MODE,
                 runner=None, torch_threads: int = 1):
        self.channel_mode = channel_mode
        self.runner = runner if runner is not None else \
            make_vae_runner(channel_mode)
        if torch_threads and self.runner.device == "cpu":
            import torch
            torch.set_num_threads(max(1, int(torch_threads)))

    def get_training_data(self, sample_idx, query_time, ww_start, hh_start,
                          patch_size, file_template):
        target_shapes = training_data.get_target_shape(query_time,
                                                       [file_template, ])
        H, W = target_shapes[0][-2:]

        patch_size = validate_patch_size(patch_size)
        if patch_size > min(H, W):
            # a larger patch would shift the crop window to negative
            # starts (numpy slice wrap-around = silent garbage)
            raise ValueError(
                f"patch_size {patch_size} exceeds the domain "
                f"({H}x{W}); cannot crop a full patch")

        # we load the entire region all at once to avoid the tiling
        # artifacts caused by cv2.resize
        sample = training_data.get_training_sample(query_time, 0, 0, W, H,
                                                   [file_template, ])

        ww_end = ww_start + patch_size
        if ww_end > W:
            diff = ww_end - W
            ww_end -= diff
            ww_start -= diff

        hh_end = hh_start + patch_size
        if hh_end > H:
            diff = hh_end - H
            hh_end -= diff
            hh_start -= diff

        crops = {
            "input": sample["input"][..., hh_start:hh_end,
                                     ww_start:ww_end],
            "input_orog": sample["input_orog"][..., hh_start:hh_end,
                                               ww_start:ww_end],
            "input_sftlf": sample["input_sftlf"][..., hh_start:hh_end,
                                                 ww_start:ww_end],
            "target": sample["target"][..., hh_start:hh_end,
                                       ww_start:ww_end],
        }
        # Codec bin-edge training data: the full-domain fields of the
        # SAME query time - a richer climatology estimate that still
        # satisfies the causality contract (train_time == sample_time).
        train_crops = {name: sample[name] for name in crops}

        data = encode_training_sample(
            self.runner, crops,
            sample_time=query_time,
            train_crops=train_crops,
            train_time=query_time,
        )

        return {
            "sample_idx": sample_idx,
            "input": data["input"],      # (1, 192, 1, h, w) float32
            "target": data["target"],    # (1,  64, 1, h, w) float32
            "query_time": query_time.isoformat(),
            "crop": [int(hh_start), int(ww_start), int(patch_size)],
        }


#: The ray actor handle: one CPU per worker, spread across nodes, task
#: retries on worker crash (mirrors the original template's decorator).
VaeWorkerActor = ray.remote(
    num_cpus=1, scheduling_strategy="SPREAD", max_restarts=-1,
    max_task_retries=3,
)(VaeWorker)


# ---------------------------------------------------------------------------
# The ray runtime environment (the working_dir shipping gotcha)
# ---------------------------------------------------------------------------


def build_runtime_env(repo_root=None):
    """The runtime_env that ships the repository to the ray workers.

    ray serialises EVERYTHING under ``working_dir`` - the virtualenv,
    .git, caches and any outputs would be shipped too (multi-GB and
    slow), so they are excluded explicitly.
    """
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[2]
    excludes = [
        ".git", ".venv", "venv", "__pycache__", ".pytest_cache",
        ".mypy_cache", ".ruff_cache", "*.pyc", "hf_cache", ".cache",
        "training_plots", "output*", "data", "tasks", "stats", "runs",
    ]
    # Forward the dataset-root overrides (and the checkpoint/test-mode
    # switches) to the workers: when connecting to an existing cluster
    # the driver's environment is NOT inherited by the workers.
    env_vars = {key: os.environ[key] for key in os.environ
                if key.startswith("TDB_")}
    if "QWEN_VAE_CKPT_PATH" in os.environ:
        env_vars["QWEN_VAE_CKPT_PATH"] = os.environ["QWEN_VAE_CKPT_PATH"]
    return {
        "working_dir": str(repo_root),
        "excludes": excludes,
        "env_vars": env_vars,
    }


# ---------------------------------------------------------------------------
# The driver
# ---------------------------------------------------------------------------


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value)


def build_training_set(args) -> None:
    logger = get_logger("build_training_set")
    logger.info(vars(args))

    total_samples = args.total_samples
    assert total_samples > 0

    training_templates = training_data.get_c2_training_pair_templates()

    file_template = None
    for tpl in training_templates:
        _, _, tgt_file = tpl
        var_name = tgt_file.split("/")[-1].split("_")[0]
        if var_name == args.var:
            file_template = tpl
            break

    assert file_template is not None, f"variable {args.var} not found"

    output_path = os.path.join(args.output_root, "data", var_name)
    if not os.path.exists(args.output_root):
        os.makedirs(args.output_root)

    # any valid time inside the dataset span resolves the domain shape
    query_time = _parse_time(args.shape_probe_time)
    target_shape = training_data.get_target_shape(query_time, [file_template, ])
    logger.info(f"variable shape: {target_shape}")

    H, W = target_shape[0][-2:]
    patch_size = validate_patch_size(args.patch_size)
    if patch_size > min(H, W):
        raise ValueError(
            f"patch_size {patch_size} exceeds the domain "
            f"({H}x{W}); cannot crop a full patch")

    compression = resolve_spatial_compression()
    latent_size = patch_size // compression
    input_z_channels = len(INPUT_LATENT_FIELDS) * QWEN_LATENT_CHANNELS
    target_z_channels = QWEN_LATENT_CHANNELS

    init_schema(output_path, total_samples,
                input_z_channels, target_z_channels,
                latent_size, latent_size,
                attrs={
                    "var_name": var_name,
                    "era5_input_template": file_template[0],
                    "pressure_level": file_template[1],
                    "barra2_target_template": file_template[2],
                    "patch_size": patch_size,
                    "latent_spatial_compression": compression,
                    "latent_channels_per_field": QWEN_LATENT_CHANNELS,
                    "input_channel_layout": [
                        f"{var_name}[0:{QWEN_LATENT_CHANNELS}]",
                        f"orog[{QWEN_LATENT_CHANNELS}:{2 * QWEN_LATENT_CHANNELS}]",
                        f"sftlf[{2 * QWEN_LATENT_CHANNELS}:{input_z_channels}]",
                    ],
                    "target_channel_layout": [var_name],
                    "channel_mode": DEFAULT_CHANNEL_MODE,
                    "unit_conversion": training_data.get_unit_conversion_coefficient(var_name),
                    "latent_shape_note":
                        "latents stored (C, h, w) per sample: the VAE's "
                        "batch and singleton frame axes are squeezed at "
                        "the write site",
                })

    sampler = TrainingSampler(
        start_time=_parse_time(args.start_time),
        end_time=_parse_time(args.end_time),
        max_crop_x_start=W - patch_size,
        max_crop_y_start=H - patch_size,
        seed=args.seed,
    )

    task_state_root = os.path.join(args.output_root, "tasks")
    if not os.path.exists(task_state_root):
        os.makedirs(task_state_root)
    task_state_path = os.path.join(task_state_root, f"{var_name}.json")

    if os.path.exists(task_state_path):
        with open(task_state_path, "r", encoding="utf-8") as fh:
            task_checkpoint = set(json.load(fh))
    else:
        task_checkpoint = set()

    # ---- running statistics of the accumulated latents ------------------
    # File layout mirrors the template: <output-root>/stats/<var>_inp.pt
    # and <var>_tgt.pt, saved after every accepted sample, loaded on
    # resume (see RunningStats for why the accumulation itself differs).
    running_stats_root = os.path.join(args.output_root, "stats")
    if not os.path.exists(running_stats_root):
        os.makedirs(running_stats_root)
    inp_stats_path = os.path.join(running_stats_root, f"{var_name}_inp.pt")
    tgt_stats_path = os.path.join(running_stats_root, f"{var_name}_tgt.pt")

    inp_running_stats = load_running_stats(inp_stats_path,
                                           input_z_channels, logger)
    tgt_running_stats = load_running_stats(tgt_stats_path,
                                           target_z_channels, logger)
    if os.path.exists(inp_stats_path):
        logger.info("resume building training set, sample index: "
                    f"{int(inp_running_stats.num_batches_tracked.item())}")

    # Reconcile the derived state (.pt stats) with the ledger (the JSON
    # checkpoint and the store's row count).  Any disagreement - a torn
    # or missing stats file, a crash between the checkpoint and the
    # stats save, a pre-stats-era output root, a shrunk schema - is
    # healed by replaying the stored rows, which is both exact and
    # idempotent.  Skipping the replay in the common (agreeing) case
    # keeps resume O(1) in the dataset size.
    with zarr.open(output_path, "r") as ds:
        num_rows = ds["input"].shape[0]
    expected_samples = len(task_checkpoint)
    inp_count = int(inp_running_stats.num_batches_tracked.item())
    tgt_count = int(tgt_running_stats.num_batches_tracked.item())
    if (inp_count != expected_samples or tgt_count != expected_samples
            or expected_samples > num_rows):
        logger.warning(
            f"running stats out of sync with the task ledger "
            f"(input={inp_count}, target={tgt_count}, "
            f"checkpoint={expected_samples}, store rows={num_rows}); "
            f"rebuilding them from the stored latents")
        written = rebuild_running_stats_from_store(
            output_path, inp_running_stats, tgt_running_stats)
        # persist the healed state immediately: a resume that adds no
        # new samples (nothing missing, or a shrunk schema) must still
        # leave the reconciled stats on disk, not the stale file
        save_running_stats(inp_running_stats, inp_stats_path)
        save_running_stats(tgt_running_stats, tgt_stats_path)
        if set(written) != task_checkpoint:
            # the data is the ground truth: adopt its written-row set as
            # the checkpoint (rows whose task was not checkpointed are
            # deterministic re-runs anyway - keeping them would only
            # double-count them into the stats)
            task_checkpoint = set(written)
            with open(task_state_path, "w", encoding="utf-8") as fh:
                json.dump(sorted(task_checkpoint), fh)
            logger.info(f"task checkpoint realigned to the "
                        f"{len(written)} stored samples")
        logger.info(f"rebuilt running stats from {len(written)} "
                    f"stored samples")

    runtime_env = build_runtime_env(getattr(args, "repo_root", None))
    # Cluster-ownership policy (see resolve_attach_address): attach ONLY
    # to a cluster the user explicitly named ($RAY_ADDRESS) or a live
    # `ray start` cluster; otherwise start a fresh local cluster that
    # THIS driver owns - and later tears down, verified.  Never attach
    # to a discovery-scan hit: in the sharded entrypoint (one builder
    # process per seed) that is exactly how a seed re-attaches to the
    # previous seed's still-dying cluster and crashes when it dies
    # mid-build.
    attach_address = resolve_attach_address(logger)
    started_cluster = False
    _ray_debug(lambda: f"pre-init discovery: {_ray_discovery_state()}")
    _ray_debug(lambda: f"pre-init live ray processes: {_list_ray_processes()}")
    _ray_debug(lambda: f"attach decision: {attach_address!r}")
    if attach_address is not None:
        if attach_address != "auto":
            # an explicit host:port never gets this build's client
            # token auto-enabled (only address in (None, "auto") does)
            _prepare_client_auth_for_attach()
        ray.init(address=attach_address, runtime_env=runtime_env)
    else:
        ray.init(num_cpus=args.max_workers, include_dashboard=False,
                 runtime_env=runtime_env)
        started_cluster = True

    # Both teardown paths need these; initialising them before the try
    # keeps the finally block defined even when actor creation itself
    # fails (e.g. the attached cluster dies before the first .remote()).
    workers = []
    obj_refs = []
    try:
        cluster_resources = ray.cluster_resources()
        logger.info(cluster_resources)
        def _post_init_identity():
            ctx = ray.get_runtime_context()
            # get_job_id()/get_node_id() return hex strings (this ray
            # build) or id objects (stock ray) - normalise both.
            return (f"post-init: attached_to_existing_cluster="
                    f"{not started_cluster} "
                    f"job_id={str(ctx.get_job_id())} "
                    f"node_id={str(ctx.get_node_id())} "
                    f"session={_ray_session_name()} "
                    f"resources={cluster_resources}")
        _ray_debug(_post_init_identity)

        max_workers = int(cluster_resources["CPU"])
        worker_threads = max(1, len(os.sched_getaffinity(0)) // max_workers)
        workers = [VaeWorkerActor.remote(channel_mode=DEFAULT_CHANNEL_MODE,
                                         torch_threads=worker_threads)
                   for _ in range(max_workers)]
        num_tasks = len(task_checkpoint)

        display_progress = min(max(math.ceil(total_samples * 0.05), 1), 1000)

        ref_task_id = {}
        task_attempts = {}
        submit_counter = 0

        def submit_task(task_id):
            nonlocal submit_counter
            worker_ref = workers[submit_counter % len(workers)]
            submit_counter += 1
            ref = worker_ref.get_training_data.remote(*task_id)
            obj_refs.append(ref)
            ref_task_id[ref] = task_id

            if task_id[0] not in task_attempts:
                task_attempts[task_id[0]] = 0

            task_attempts[task_id[0]] += 1

            if task_attempts[task_id[0]] >= MAX_TASK_ATTEMPTS:
                raise Exception(f"task {task_id} failed too many times")

        def resample(ref):
            """Drop a failed/NaN sample and submit a fresh (time, crop)
            draw under the same task index (mirrors the template)."""
            _task_id = ref_task_id[ref]
            del ref_task_id[ref]
            new_task_id = _task_id[:1] + sampler.__next__() + _task_id[-2:]
            if args.verbose > 0:
                logger.info(f"task {_task_id} discarded, "
                            f"re-attempting {new_task_id}")
            submit_task(new_task_id)

        for idx, (ts, crop_x_start, crop_y_start) in enumerate(sampler):
            if idx in task_checkpoint:
                continue

            if num_tasks >= total_samples:
                break

            task_id = (idx, ts, crop_x_start, crop_y_start, patch_size,
                       file_template)
            submit_task(task_id)

            is_last = idx + 1 >= total_samples

            while is_last or len(obj_refs) >= max_workers * 2:
                ready_refs, obj_refs = ray.wait(obj_refs, num_returns=1)
                for ref in ready_refs:
                    try:
                        data = ray.get(ref)
                    except Exception as exc:
                        if args.verbose > 0:
                            logger.info(f"task {ref_task_id[ref]} failed, "
                                        f"exception: {exc}")
                        resample(ref)
                        continue

                    if np.any(np.isnan(data["input"])) or \
                            np.any(np.isnan(data["target"])):
                        resample(ref)
                        continue

                    task_id = ref_task_id[ref]
                    del task_attempts[task_id[0]]
                    del ref_task_id[ref]
                    num_tasks += 1

                    with zarr.open(output_path, "a") as ds:
                        # squeeze the VAE's batch axis and singleton
                        # frame axis at the write site: (C, h, w) per sample
                        ds["input"][data["sample_idx"]] = \
                            data["input"][0, :, 0]
                        ds["target"][data["sample_idx"]] = \
                            data["target"][0, :, 0]

                    task_checkpoint.add(task_id[0])
                    with open(task_state_path, "w", encoding="utf-8") as fh:
                        json.dump(sorted(task_checkpoint), fh)

                    # Running statistics: fold in exactly the arrays that
                    # were just written to the store ((C, h, w) - the
                    # worker payload's batch and frame axes squeezed, as
                    # in the zarr write above), then persist both
                    # accumulators.  Deliberately AFTER the checkpoint
                    # save: a crash in between leaves the stats one
                    # sample behind, which the startup reconciliation
                    # heals by replay; the other order would re-run an
                    # already-counted sample and double-count it.
                    inp_running_stats.update(data["input"][0, :, 0])
                    save_running_stats(inp_running_stats, inp_stats_path)
                    tgt_running_stats.update(data["target"][0, :, 0])
                    save_running_stats(tgt_running_stats, tgt_stats_path)

                    if num_tasks == 1 or num_tasks % display_progress == 0 \
                            or is_last:
                        logger.info(f"{num_tasks}/{total_samples} done")

                if num_tasks >= total_samples:
                    is_last = False
    finally:
        # Drop the actors first (owned cluster: consistent, faster
        # teardown; attached cluster: the actors must not keep holding
        # CPUs/memory on a cluster that outlives this driver).
        _kill_worker_actors(workers, logger)
        if not ray.is_initialized():
            # ray.init itself failed (or the driver never reached it):
            # nothing to tear down - and no `return` here, a return in
            # a finally would swallow the exception being propagated.
            _ray_debug("shutdown: ray never initialised - nothing to "
                       "tear down")
        elif started_cluster:
            # Own cluster: tear it down AND WAIT for the processes to
            # actually exit.  The template's bare ray.shutdown()
            # (wait_for_processes=False) sends SIGTERM/SIGKILL with a
            # 1 s grace window per process and returns as soon as the
            # signals are dispatched - the python process then exits
            # while the cluster is still dying, and the NEXT builder
            # run (the sharded entrypoint runs one per seed, each in
            # its own process) can discover those leftover raylets by
            # system-wide scan and attach to the half-dead cluster.
            # Waiting here serialises seed N's teardown strictly
            # before seed N+1's discovery, so no seed can ever attach
            # to a previous seed's cluster.  The wait is bounded in
            # ray (a process that survives SIGKILL - uninterruptible
            # syscall, e.g. a GCS RocksDB fsync on slow storage - is
            # logged and abandoned after 30 s) and such stragglers
            # are this process's children, so the kernel's
            # PR_SET_PDEATHSIG collects them as soon as THIS process
            # exits.
            gc.collect()
            _t0 = time.monotonic()
            _ray_debug("shutdown: calling "
                       "ray.shutdown(wait_for_processes=True)")
            _shutdown_ray_waiting(logger)
            _ray_debug(lambda: f"shutdown: ray.shutdown() returned after "
                              f"{time.monotonic() - _t0:.2f}s")
            # Verify the teardown actually finished (one scan; cheap,
            # and this is the guarantee the next seed run relies on):
            leftover = _list_ray_processes()
            if leftover:
                logger.warning(
                    f"ray cluster processes still alive after "
                    f"ray.shutdown(): {leftover}; "
                    f"they are this driver's children - the kernel's "
                    f"PR_SET_PDEATHSIG terminates them when this "
                    f"process exits (D-state stragglers).  The next "
                    f"builder run must NOT attach to them "
                    f"(see resolve_attach_address).")
            else:
                _ray_debug("shutdown: verified - no ray processes left")
        else:
            # Attached to a cluster we do not own: disconnect only
            # (ray.shutdown() never kills processes this driver did
            # not start); the actors above are already killed, so the
            # cluster is left exactly as the user started it.
            ray.shutdown()
            _ray_debug("shutdown: disconnected from the attached cluster "
                       "(left it running - it is not ours)")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build an ERA5->BARRA2 latent training set "
                    "(optimal codec x Qwen-Image-2.1 VAE).")
    parser.add_argument("--var", required=True,
                        help="BARRA2 variable name (e.g. tas, ta850)")
    parser.add_argument("--total-samples", type=int, required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--max-workers", type=int,
                        default=len(os.sched_getaffinity(0)))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE,
                        help="spatial crop size (default 256, must be a "
                             "multiple of 16)")
    parser.add_argument("--start-time", default="2000-01-01T00:00:00",
                        help="sampler window start (ISO)")
    parser.add_argument("--end-time", default="2022-12-31T23:00:00",
                        help="sampler window end (ISO)")
    parser.add_argument("--shape-probe-time", default="2022-01-01T01:00:00",
                        help="any valid dataset time used to resolve the "
                             "domain shape")
    args = parser.parse_args(argv)

    build_training_set(args)


if __name__ == "__main__":
    main()
