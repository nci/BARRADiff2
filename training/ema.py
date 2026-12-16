"""Step-based exponential moving average of the network weights.

:class:`EMA` tracks one exponential moving average of every trainable
weight (and copies non-trainable buffers verbatim).  The decay is
specified by a *halflife in optimizer steps*: after ``halflife_steps``
steps, the distance to the current weight has decayed to half.  An
optional rampup starts the effective halflife small and lets it grow
linearly with the training step (``min(halflife, step * rampup_ratio)``)
so the very first EMA values are not dominated by the random
initialisation.

Two residency modes:

* **device-resident** (``cpu_offload=False``, the default): a full
  ``copy.deepcopy`` of the network lives on the training device; every
  update lerps its parameters in place (both plain tensors and FSDP
  DTensors - the EMA copy is FSDP-wrapped by the training loop exactly
  like the training network).
* **CPU-offloaded** (``cpu_offload=True``): the EMA weights live in
  HOST memory on rank 0 ONLY - no device memory is held.  The host
  copy is materialised from the network's CURRENT weights at
  construction (the exact deepcopy-equivalent of the device-resident
  mode, so both modes produce the SAME averages; a checkpoint load
  overwrites it on resume).  On every update the (possibly
  FSDP-sharded) network weights are gathered to full tensors
  (``DTensor.full_tensor()`` is collective: every rank participates in
  the gather, only rank 0 keeps the CPU copy) and the EMA lerp runs on
  the CPU tensors.  GPU<->host sync is expensive, so
  ``update_every_n_steps`` throttles the cadence.

Throttled cadence: with ``update_every_n_steps = N`` the update fires
on steps ``N, 2N, 3N, ...`` and the EMA math uses the TRUE elapsed
interval (``N`` steps, or whatever the actual gap since the last fired
update was - tracked in the tracker state and restored with it), so the
result is the same average the every-step EMA with the same halflife
would produce, not a faster-decaying approximation.

The tracker implements the checkpoint protocol the
:class:`~training.checkpointer.Checkpointer` expects of EMA targets:
``full_state_dict()`` (rank 0: the full CPU state dict; other ranks:
None) and ``load_full_state_dict(dict)``.
"""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from training.checkpointer import (get_full_state_dict,
                                   load_full_state_dict_into_model)

__all__ = ["EMA"]


def _distributed_rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


class EMA:
    """Exponential moving average of a network's weights (step-based).

    Args:
        net: the training network.  In device-resident mode a deepcopy
            is taken IMMEDIATELY (before any FSDP wrapping the caller
            applies afterwards) - the training loop wraps the tracker's
            :attr:`module` together with the training network.  In
            CPU-offload mode the host copy on rank 0 is materialised
            from the network's current weights IMMEDIATELY (the
            deepcopy-equivalent start), so both modes track the same
            average; a checkpoint load overwrites it on resume.
        halflife_steps: EMA halflife in optimizer steps (>= 1).
        rampup_ratio: early-training halflife rampup factor (the
            effective halflife is ``min(halflife_steps,
            cur_step * rampup_ratio)``); ``None`` disables the rampup.
        update_every_n_steps: fire an update every N steps (>= 1).  The
            EMA math compensates for the interval, so any N yields the
            same average - N only trades update cost for cadence.
        cpu_offload: keep the EMA weights in host memory on rank 0
            instead of a device-resident copy.
    """

    def __init__(self, net: torch.nn.Module,
                 halflife_steps: int = 100,
                 rampup_ratio: Optional[float] = 0.09,
                 update_every_n_steps: int = 1,
                 cpu_offload: bool = False):
        if halflife_steps < 1:
            raise ValueError(f"halflife_steps must be >= 1, got {halflife_steps}")
        if update_every_n_steps < 1:
            raise ValueError(
                f"update_every_n_steps must be >= 1, got {update_every_n_steps}")
        if rampup_ratio is not None and rampup_ratio < 0:
            raise ValueError(
                f"rampup_ratio must be non-negative or None, got {rampup_ratio}")

        self.net = net
        self.halflife_steps = int(halflife_steps)
        self.rampup_ratio = rampup_ratio
        self.update_every_n_steps = int(update_every_n_steps)
        self.cpu_offload = bool(cpu_offload)
        # The step the last fired update ran at; None until then.  This
        # is part of the tracker state so a resumed run computes the
        # exact decay interval across the interruption.
        self.last_update_step: Optional[int] = None

        self._rank = _distributed_rank()

        if self.cpu_offload:
            # Rank 0's host copy: an OrderedDict name -> CPU tensor,
            # materialised from the network's current weights (the
            # deepcopy-equivalent of the device-resident mode; a
            # checkpoint load overwrites it on resume).  Works for both
            # plain modules and FSDP-wrapped ones (the gather is
            # collective - every rank must run this constructor).
            self.cpu_state = get_full_state_dict(net) if self._rank == 0 else None
            self.module = None
        else:
            self.module = copy.deepcopy(net)
            self.module.eval().requires_grad_(False)
            self.cpu_state = None

        self._buffer_names = {name for name, _ in net.named_buffers()}

    # ------------------------------------------------------------------ #
    # EMA math
    # ------------------------------------------------------------------ #

    def _beta(self, cur_step: int, dt: int) -> float:
        """The decay factor for an update at ``cur_step`` spanning ``dt``
        steps: ``beta = 0.5 ** (dt / effective_halflife)``.

        With the rampup the effective halflife grows linearly with the
        training step, so early updates follow the weights closely
        (beta ~ 0) and the average becomes unbiased quickly.  The tiny
        floor in the divisor keeps the very first steps (effective
        halflife ~ 0) finite: beta -> 0, i.e. the EMA snaps to the
        current weights, exactly the intended cold-start behaviour.
        """
        halflife = float(self.halflife_steps)
        if self.rampup_ratio is not None:
            halflife = min(halflife, cur_step * self.rampup_ratio)
        return 0.5 ** (dt / max(halflife, 1e-8))

    def _should_fire(self, cur_step: int) -> bool:
        if self.update_every_n_steps <= 1:
            return True
        return cur_step % self.update_every_n_steps == 0

    # ------------------------------------------------------------------ #
    # updates
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def update(self, cur_step: int) -> bool:
        """Advance the EMA to ``cur_step``; returns whether it fired.

        Called once per optimizer step by the training loop.  Off-cadence
        calls are no-ops (the GPU<->CPU sync of the offloaded mode is
        what the cadence exists to amortise); the fired update uses the
        TRUE interval since the last fired update.
        """
        if not self._should_fire(cur_step):
            return False

        if self.last_update_step is None:
            dt = self.update_every_n_steps
        else:
            dt = cur_step - self.last_update_step
        if dt < 0:
            raise ValueError(
                f"EMA update at step {cur_step} but the last update ran at "
                f"{self.last_update_step}: the step counter went backwards")
        if dt == 0:
            return False  # multiple updates within one step: nothing to do

        beta = self._beta(cur_step, dt)
        self.last_update_step = cur_step

        if self.cpu_offload:
            self._update_cpu(beta)
        else:
            self._update_device(beta)
        return True

    @torch.no_grad()
    def _update_device(self, beta: float) -> None:
        """Device-resident update: lerp every parameter in place.

        Works unchanged for FSDP DTensors: the EMA module is wrapped on
        the same mesh as the training network, so parameter and EMA
        tensors carry identical placements and the lerp is local.
        Buffers are not lerped (they are not trained); :meth:`get`
        refreshes them from the network.
        """
        assert self.module is not None
        for p_net, p_ema in zip(self.net.parameters(), self.module.parameters()):
            p_ema.lerp_(p_net, 1 - beta)

    @torch.no_grad()
    def _update_cpu(self, beta: float) -> None:
        """CPU-offloaded update: gather full weights, lerp on the host.

        ``DTensor.full_tensor()`` is collective over the shard mesh, so
        EVERY rank walks the state dict (and drops the gathered tensor
        again); only rank 0 keeps the CPU copy and performs the EMA
        math.  The first fired update materialises the host state.
        """
        sharded_sd = self.net.state_dict()
        gathered = {}
        for param_name, sharded_param in sharded_sd.items():
            if isinstance(sharded_param, DTensor):
                full_param = sharded_param.full_tensor()
            else:
                full_param = sharded_param.detach().clone()

            if self._rank == 0:
                gathered[param_name] = full_param.cpu()
            else:
                del full_param

        if self._rank != 0:
            return

        if self.cpu_state is None:
            # Defensive only: the constructor materialises the host
            # copy, so this is unreachable in the normal flow - it
            # keeps a hand-built tracker (no constructor) from crashing.
            self.cpu_state = gathered
            return

        for name, full_param in gathered.items():
            ema_param = self.cpu_state.get(name)
            if ema_param is None or name in self._buffer_names:
                # buffers (and anything new) are copied, not averaged
                self.cpu_state[name] = full_param.clone()
            else:
                if ema_param.shape != full_param.shape:
                    raise RuntimeError(
                        f"EMA state {name} has shape {tuple(ema_param.shape)} "
                        f"but the network weight has {tuple(full_param.shape)}; "
                        "the architecture changed under a live EMA")
                ema_param.lerp_(full_param, 1 - beta)

    # ------------------------------------------------------------------ #
    # access + checkpoint protocol
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def get(self):
        """The current EMA weights.

        Device-resident mode: the :attr:`module` with its buffers
        refreshed from the network (the classic contract - buffers are
        never averaged, so they are synced on read).  CPU-offloaded
        mode: rank 0's host state dict, or None on the other ranks.
        """
        if self.cpu_offload:
            return self.cpu_state
        assert self.module is not None
        for b_net, b_ema in zip(self.net.buffers(), self.module.buffers()):
            b_ema.copy_(b_net)
        return self.module

    def full_state_dict(self) -> Optional[dict]:
        """Full CPU state dict for checkpointing (rank 0), None elsewhere.

        The checkpoint files hold full tensors gathered from every
        shard, so this is what :class:`~training.checkpointer.Checkpointer`
        writes for a CPU-offloaded EMA - and, via the shared gather
        helper, for a device-resident one.
        """
        if self.cpu_offload:
            if self._rank != 0:
                return None
            assert self.cpu_state is not None, \
                "the CPU-offloaded EMA state must exist (the constructor " \
                "materialises it)"
            return {name: tensor.clone()
                    for name, tensor in self.cpu_state.items()}
        assert self.module is not None
        return get_full_state_dict(self.module)

    def load_full_state_dict(self, full_sd: dict) -> None:
        """Restore the EMA weights from a full CPU state dict.

        Device-resident mode: every rank re-shards the state into its
        EMA module.  CPU-offloaded mode: rank 0 keeps the CPU copy,
        the other ranks have nothing to restore.
        """
        if self.cpu_offload:
            if self._rank == 0:
                self.cpu_state = {name: tensor.clone()
                                  for name, tensor in full_sd.items()}
            return
        assert self.module is not None
        load_full_state_dict_into_model(self.module, full_sd)

    # ------------------------------------------------------------------ #
    # tracker state (the tiny non-weight part)
    # ------------------------------------------------------------------ #

    def state_dict(self) -> dict:
        """The tracker's own (non-weight) state for the training state.

        The weights themselves are checkpointed separately (via
        :meth:`full_state_dict`); what lives here is the update-cadence
        bookkeeping a resume needs to compute the exact decay interval.
        """
        return {
            'last_update_step': self.last_update_step,
            'halflife_steps': self.halflife_steps,
            'rampup_ratio': self.rampup_ratio,
            'update_every_n_steps': self.update_every_n_steps,
            'cpu_offload': self.cpu_offload,
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore the tracker state (see :meth:`state_dict`)."""
        self.last_update_step = state.get('last_update_step')
        # Config drift on resume is a wiring error, not a silent change
        # of the EMA definition.
        for key, expected in (('halflife_steps', self.halflife_steps),
                              ('rampup_ratio', self.rampup_ratio),
                              ('update_every_n_steps', self.update_every_n_steps),
                              ('cpu_offload', self.cpu_offload)):
            saved = state.get(key, expected)
            if saved != expected:
                raise ValueError(
                    f"the checkpoint's EMA was configured with {key}={saved!r} "
                    f"but this run uses {key}={expected!r}; resuming with a "
                    "different EMA definition silently changes the average")
