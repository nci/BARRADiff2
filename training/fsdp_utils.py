"""Distributed-training helpers: device meshes and FSDP compatibility.

The training loop shards the network with FSDP2 (``fully_shard``) over
a two-dimensional device mesh - a "shard" dimension (parameters are
split across it) times a "replicate" dimension (full copies of the
sharded model) - so a 4-process run with ``model_shards=2`` trains as a
2x2 mesh with data-parallel gradient reduction across BOTH dimensions.

This module owns:

* :func:`build_device_mesh` - the (replicate x shard) mesh construction
  and its validation (a mis-shaped world size must fail before any
  collective, not inside one);
* :func:`install_cpu_fsdp_shims` - the compatibility shims that make
  FSDP2 usable on CPU with the gloo backend.  They are installed only
  when actually running on CPU and are inert on CUDA.  Two torch-2.7
  gaps are covered:

  1. **gloo has no ``ReduceOp.AVG``**: FSDP2's default fp32/bf16
     gradient reduction uses NCCL's built-in averaging; on gloo the
     divide factors are forced to the explicit predivide/postdivide
     scheme (a SUM plus two elementwise divisions - numerically the
     same averaging, already torch's own fallback for fp16).
  2. **``torch.cpu.Stream.record_event`` returns ``None``**: the HSDP
     all-reduce path records a stream event after the replicate-group
     reduction and asserts it is not None, which no CPU stream can
     satisfy.  CPU execution is synchronous, so a no-op event object is
     semantically exact; ``torch.accelerator.current_stream`` is given
     a CPU fallback for the one FSDP2 call site that hardcodes the
     accelerator API.

  Without these shims the CPU/gloo test path (the only path available
  in a GPU-less session) cannot execute the same distributed code the
  CUDA runs execute; with them the SAME training loop runs unchanged.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.distributed.device_mesh import DeviceMesh

__all__ = ["build_device_mesh", "install_cpu_fsdp_shims",
           "fsdp_shims_installed"]


def build_device_mesh(world_size: int, model_shards: int, device_type: str) -> DeviceMesh:
    """Build the (replicate x shard) FSDP device mesh.

    * ``world_size == model_shards``: a 1-D mesh, pure sharding.
    * ``world_size`` a multiple of ``model_shards``: a 2-D mesh
      ``(world_size / model_shards) x model_shards`` with dimension
      names ``['replicate', 'shard']`` - gradient reductions average
      over both dimensions (standard data-parallel semantics).
    * anything else: an error (a partial replicate group would silently
      produce wrong gradient averages).

    Returns:
        The :class:`~torch.distributed.device_mesh.DeviceMesh` to pass
        as ``fully_shard(..., mesh=...)``.
    """
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if model_shards < 1:
        raise ValueError(f"model_shards must be >= 1, got {model_shards}")

    mesh = np.arange(world_size)
    if world_size == model_shards:
        mesh_list = mesh.tolist()
        mesh_dim_names = None
    elif world_size % model_shards == 0:
        mesh_list = mesh.reshape(-1, model_shards).tolist()
        mesh_dim_names = ['replicate', 'shard']
    else:
        raise ValueError(
            f"world_size ({world_size}) must equal or be a multiple of "
            f"model_shards ({model_shards}); a partial shard/replicate "
            "group cannot reduce gradients correctly")

    return DeviceMesh(device_type=device_type, mesh=mesh_list,
                      mesh_dim_names=mesh_dim_names)


def fsdp_shims_installed() -> bool:
    """True once :func:`install_cpu_fsdp_shims` has run (idempotence
    marker - installing twice would re-wrap the patched functions)."""
    return getattr(torch.cpu.Stream.record_event, "_barradiff_shim", False)


def install_cpu_fsdp_shims() -> None:
    """Install the CPU/gloo FSDP2 compatibility shims (idempotent).

    Inert on CUDA-only runs: the shims only alter behaviour when the
    active distributed backend is gloo (CPU) or when torch has no
    usable accelerator at the call site.
    """
    if fsdp_shims_installed():
        return

    # -- shim 1: gloo-compatible gradient division --------------------- #
    import torch.distributed.fsdp._fully_shard._fsdp_collectives as collectives

    original_divide_factors = collectives._get_gradient_divide_factors

    def _gloo_safe_divide_factors(reduce_scatter_group, all_reduce_group,
                                  reduce_dtype, device_type=""):
        if torch.distributed.is_initialized() and \
                torch.distributed.get_backend() == "gloo":
            # Force the explicit predivide/postdivide scheme: gloo has no
            # ReduceOp.AVG.  The factors are torch's own fp16 fallback
            # (divide by ~sqrt(N) before and after the SUM reduction),
            # applied verbatim so the fp32 gloo path reduces exactly like
            # the fp16 CUDA path does.
            data_parallel_size = reduce_scatter_group.size()
            if all_reduce_group is not None:
                data_parallel_size *= all_reduce_group.size()
            factor: int = 1
            while data_parallel_size % factor == 0 and data_parallel_size / factor > factor:
                factor *= 2
            factor = float(factor)
            return (factor, data_parallel_size / factor)
        return original_divide_factors(reduce_scatter_group, all_reduce_group,
                                       reduce_dtype, device_type)

    collectives._get_gradient_divide_factors = _gloo_safe_divide_factors

    # -- shim 2: usable CPU stream events + accelerator fallback -------- #
    # CPU execution is synchronous: a no-op event is semantically exact,
    # and it unblocks the HSDP all-reduce bookkeeping that asserts a
    # non-None event after the replicate-group reduction.
    def _record_event(self):
        return torch.cpu.Event()

    _record_event._barradiff_shim = True
    torch.cpu.Stream.record_event = _record_event

    original_current_stream = torch.accelerator.current_stream

    def _cpu_fallback_current_stream():
        if not torch.cuda.is_available():
            return torch.cpu.current_stream()
        return original_current_stream()

    torch.accelerator.current_stream = _cpu_fallback_current_stream
