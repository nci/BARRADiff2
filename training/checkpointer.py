"""Checkpoint save/load for the distributed training run.

Checkpoint layout (one folder per saved step, written atomically via a
``*_tmp`` staging folder that is moved into place last)::

    <run_dir>/<api>/<step>/training_states.pt   # step / sample counters, model_args
    <run_dir>/<api>/<step>/model_state_dict.pt  # full (gathered) model weights
    <run_dir>/<api>/<step>/ema_state_dict.pt.N  # full EMA weights (N = index)
    <run_dir>/<api>/<step>/optim_state_dict.pt  # full optimizer state

``api`` is ``dtensor_api`` (the default: explicit DTensor gather/scatter
via :func:`get_full_state_dict` / :func:`load_full_state_dict_into_model`)
or ``dcp_api`` (the torch.distributed.checkpoint state-dict API).

All files hold FULL (unsharded) CPU tensors and are written by rank 0
only; every rank participates in the gathers (``DTensor.full_tensor``
is collective).  Because the files are full state dicts, the inference
script can load them with a plain ``torch.load`` + ``load_state_dict``
- that format is the contract :mod:`inference` implements.

History retention: :class:`Checkpointer` keeps only the
``keep_n_latest_checkpoints`` step folders with the numerically
largest step numbers (default 5, ``None`` keeps everything) - each
checkpoint is several GB, so an unbounded history would exhaust the
output filesystem over a long run.

The EMA arguments accept either an ``nn.Module`` (a device-resident EMA
copy) or any object implementing the two-method protocol
``full_state_dict() -> dict | None`` / ``load_full_state_dict(dict)``
(the :class:`~training.ema.EMA` tracker implements it for both its
device-resident and its CPU-offloaded mode), so checkpointing stays
identical no matter where the EMA weights live.
"""

import os
import shutil

import torch
import torch.nn as nn
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
    StateDictOptions,
)
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import distribute_tensor, DTensor

from training.logger import get_logger

STATES_CHECKPOINT = "training_states.pt"
MODEL_CHECKPOINT = "model_state_dict.pt"
EMA_CHECKPOINT = "ema_state_dict.pt"
OPTIM_CHECKPOINT = "optim_state_dict.pt"
PARAMS = "params"


# ---------------------------------------------------------------------------
# Full <-> sharded state-dict conversion (shared with the EMA tracker)
# ---------------------------------------------------------------------------


def get_full_state_dict(model: nn.Module) -> dict:
    """Gather a (possibly FSDP-sharded) state dict to full CPU tensors.

    Every rank must call this (``DTensor.full_tensor`` is collective);
    only rank 0 keeps the result, the other ranks return an empty dict.
    """
    is_rank_zero = not torch.distributed.is_initialized() or \
        torch.distributed.get_rank() == 0

    sharded_sd = model.state_dict()
    cpu_state_dict = {}
    for param_name, sharded_param in sharded_sd.items():
        if isinstance(sharded_param, DTensor):
            full_param = sharded_param.full_tensor()
        else:
            full_param = sharded_param.detach().clone()

        if is_rank_zero:
            cpu_state_dict[param_name] = full_param.cpu()
        else:
            del full_param
    return cpu_state_dict


def load_full_state_dict_into_model(model: nn.Module, full_sd: dict) -> None:
    """Load a full CPU state dict into a (possibly FSDP-sharded) model.

    DTensor entries are re-sharded onto the parameter's own mesh and
    placements (``distribute_tensor``), plain tensors are converted
    verbatim.  The values are **copied into the live parameters**
    (``load_state_dict`` default semantics, never ``assign=True``):
    assignment would REPLACE the ``Parameter`` objects and silently
    orphan every reference held elsewhere - most critically the
    optimizer's, which would keep stepping the detached originals while
    the module trains the new ones, so a resumed run would silently
    stop learning (pinned by the resume-bit-identity distributed test).
    Same-spec DTensor copies are local ops, so this is also cheap.

    Consequently the loaded module must hold real (non-meta) tensors.
    """
    meta_sharded_sd = model.state_dict()
    sharded_sd = {}
    for param_name, full_tensor in full_sd.items():
        sharded_meta_param = meta_sharded_sd.get(param_name)
        if sharded_meta_param is None:
            raise KeyError(
                f"the checkpoint contains parameter {param_name!r} but the "
                "model does not - a stale or foreign checkpoint must fail "
                "loudly, not partially load")
        if isinstance(sharded_meta_param, DTensor):
            sharded_tensor = distribute_tensor(
                full_tensor,
                sharded_meta_param.device_mesh,
                sharded_meta_param.placements,
            )
        else:
            sharded_tensor = full_tensor.to(sharded_meta_param.device)
        sharded_sd[param_name] = sharded_tensor
    model.load_state_dict(sharded_sd, strict=False, assign=False)


def get_full_optimizer_state_dict(model: nn.Module,
                                  opt: torch.optim.Optimizer) -> dict:
    """Gather the optimizer state to full CPU tensors (rank 0 only)."""
    is_rank_zero = not torch.distributed.is_initialized() or \
        torch.distributed.get_rank() == 0

    sharded_sd = opt.state_dict()
    sharded_state = sharded_sd["state"]
    full_state = {}
    for group_id, sharded_group in sharded_state.items():
        group_state = {}
        for attr, sharded_tensor in sharded_group.items():
            if isinstance(sharded_tensor, DTensor):
                full_tensor = sharded_tensor.full_tensor()
            else:
                # e.g. Adam's scalar "step" counter - plain tensor
                full_tensor = sharded_tensor.detach().clone()
            if is_rank_zero:
                group_state[attr] = full_tensor.cpu()
            else:
                del full_tensor
        if is_rank_zero:
            full_state[group_id] = group_state
        else:
            del group_state
    if is_rank_zero:
        return {
            "param_groups": sharded_sd["param_groups"],
            "state": full_state,
        }
    return {}


def load_full_optimizer_state_dict(model: nn.Module,
                                   opt: torch.optim.Optimizer,
                                   full_sd: dict) -> None:
    """Load a full CPU optimizer state into a (possibly sharded) optimizer.

    Works even when the optimizer has never stepped (its per-parameter
    state is still empty): every saved state entry is re-sharded onto
    the matching parameter's mesh/placements directly, so a fresh
    optimizer restores exactly - momentum restored only after a real
    step (the silently-empty state bug) is what this replaces.
    """
    current = opt.state_dict()
    param_groups = current["param_groups"]
    state = current["state"]

    full_param_groups = full_sd["param_groups"]
    full_state = full_sd["state"]

    # The optimizer's flat parameter ids are positions in this list, in
    # construction order - identical on every rank and in the run that
    # wrote the checkpoint (the optimizer is built from the same
    # net.parameters() sequence).
    flat_params = [p for group in opt.param_groups for p in group["params"]]

    for param_group, full_param_group in zip(param_groups, full_param_groups):
        for key, value in full_param_group.items():
            if key == PARAMS:
                continue
            param_group[key] = value
        for pid, full_pid in zip(param_group[PARAMS], full_param_group[PARAMS]):
            if full_pid not in full_state:
                continue
            param = flat_params[full_pid] if full_pid < len(flat_params) else None
            full_param_state = full_state[full_pid]
            new_state = {}
            for attr, full_tensor in full_param_state.items():
                if isinstance(param, DTensor) and attr != "step" \
                        and tuple(full_tensor.shape) == tuple(param.shape):
                    new_state[attr] = distribute_tensor(
                        full_tensor, param.device_mesh, param.placements)
                else:
                    # scalar counters ("step") and plain-tensor states
                    new_state[attr] = full_tensor
            state[pid] = new_state

    opt.load_state_dict({
        "param_groups": param_groups,
        "state": state,
    })


# ---------------------------------------------------------------------------
# The checkpoint folder layout
# ---------------------------------------------------------------------------


def list_checkpoint_steps(path) -> list:
    """All numeric ``<step>`` subfolders of ``path``, ascending.

    Non-numeric entries (staging leftovers like ``42_tmp``, stray
    files, foreign directories) are skipped - they must never crash a
    scan nor be mistaken for a checkpoint.
    """
    steps = []
    if not os.path.exists(path):
        return steps
    for name in os.listdir(path):
        if os.path.isdir(os.path.join(path, name)):
            try:
                steps.append(int(name))
            except ValueError:
                pass  # Skip non-numeric folder names
    return sorted(steps)


def get_latest_checkpoint_folder(path):
    """The numerically largest ``<step>`` subfolder of ``path`` (None if
    there is none) - the checkpoint a resume or an inference run picks."""
    steps = list_checkpoint_steps(path)
    return steps[-1] if steps else None


class Checkpointer:
    """Save/restore the whole training state under ``<folder>/<api>/<step>``.

    ``keep_n_latest_checkpoints`` bounds the checkpoint history: after
    every successful save only the ``N`` subfolders with the
    numerically largest step numbers are kept and the older ones are
    deleted.  ``None`` disables pruning (every checkpoint is kept).
    """

    def __init__(self, folder: str, dcp_api: bool = False,
                 keep_n_latest_checkpoints: int = 5):
        if keep_n_latest_checkpoints is not None \
                and keep_n_latest_checkpoints < 1:
            # A non-positive budget would delete EVERY checkpoint -
            # including the one just written - and the next resume
            # would silently start from scratch; fail loudly instead.
            raise ValueError(
                f"keep_n_latest_checkpoints must be >= 1 or None, got "
                f"{keep_n_latest_checkpoints}")
        self.folder = folder
        self.dcp_api = dcp_api
        self.api_dir = 'dcp_api' if dcp_api else 'dtensor_api'
        self.keep_n_latest_checkpoints = keep_n_latest_checkpoints
        self.last_training_time = get_latest_checkpoint_folder(
            f"{folder}/{self.api_dir}"
        )
        self.logger = get_logger(__name__)

    def is_empty(self):
        return self.last_training_time is None

    @property
    def _last_dir(self) -> str:
        return f"{self.folder}/{self.api_dir}/{self.last_training_time}"

    # ------------------------------------------------------------- load #

    def load_model(self, model: nn.Module):
        last_model_checkpoint = f"{self._last_dir}/{MODEL_CHECKPOINT}"
        if _is_rank_zero():
            self.logger.info(f'loading model checkpoint: {last_model_checkpoint}')
        if self.dcp_api:
            full_sd = torch.load(
                last_model_checkpoint, mmap=True, weights_only=True, map_location="cpu"
            )
            set_model_state_dict(
                model=model,
                model_state_dict=full_sd,
                options=StateDictOptions(
                    full_state_dict=True,
                    broadcast_from_rank0=True,
                ),
            )
            return
        full_sd = torch.load(
            last_model_checkpoint, mmap=True, weights_only=True, map_location="cpu"
        )
        load_full_state_dict_into_model(model, full_sd)

    def load_ema(self, emas: list):
        """Restore every saved EMA checkpoint into its tracker.

        ``emas[i]`` is either an ``nn.Module`` (device-resident EMA copy)
        or an object with ``load_full_state_dict(dict)`` (the EMA
        tracker protocol; rank 0 holds the weights, other ranks no-op).
        """
        last_model_dir = self._last_dir
        for name in sorted(os.listdir(last_model_dir)):
            if not name.startswith(EMA_CHECKPOINT):
                continue
            ema_idx = int(name.split('.')[-1])
            if ema_idx >= len(emas):
                raise IndexError(
                    f"the checkpoint contains EMA[{ema_idx}] but only "
                    f"{len(emas)} EMA target(s) were given")
            ema_checkpoint_path = os.path.join(last_model_dir, name)
            target = emas[ema_idx]
            if _is_rank_zero():
                self.logger.info(f'loading EMA[{ema_idx}] checkpoint: {ema_checkpoint_path}')
            if isinstance(target, nn.Module):
                self.load_model_into(target, ema_checkpoint_path)
            elif hasattr(target, 'load_full_state_dict'):
                full_sd = torch.load(
                    ema_checkpoint_path, mmap=True, weights_only=True,
                    map_location="cpu")
                target.load_full_state_dict(full_sd)
            else:
                raise TypeError(
                    f"EMA targets must be nn.Module or implement "
                    f"load_full_state_dict(), got {type(target).__name__}")

    def load_model_into(self, model: nn.Module, checkpoint_path: str):
        """Load one full model-state-dict file into ``model``."""
        full_sd = torch.load(
            checkpoint_path, mmap=True, weights_only=True, map_location="cpu"
        )
        if self.dcp_api:
            set_model_state_dict(
                model=model,
                model_state_dict=full_sd,
                options=StateDictOptions(
                    full_state_dict=True,
                    broadcast_from_rank0=True,
                ),
            )
            return
        load_full_state_dict_into_model(model, full_sd)

    def load_optim(self, model: nn.Module, opt: torch.optim.Optimizer):
        last_optim_checkpoint = f"{self._last_dir}/{OPTIM_CHECKPOINT}"
        if _is_rank_zero():
            self.logger.info(f'loading optimizer states: {last_optim_checkpoint}')
        full_sd = torch.load(
            last_optim_checkpoint, mmap=True, weights_only=True, map_location="cpu"
        )
        if self.dcp_api:
            set_optimizer_state_dict(
                model=model,
                optimizers=opt,
                optim_state_dict=full_sd,
                options=StateDictOptions(
                    full_state_dict=True,
                    broadcast_from_rank0=True,
                ),
            )
            return
        load_full_optimizer_state_dict(model, opt, full_sd)

    def load(self, model: nn.Module, emas: list,
             optim: torch.optim.Optimizer, training_states: dict):
        """Restore everything: model, EMA(s), optimizer, training state.

        ``training_states`` is updated IN PLACE (the caller's dict keeps
        its identity - the training loop mutates it as it runs).
        """
        self.load_model(model)
        self.load_ema(emas)
        self.load_optim(model, optim)

        last_states_checkpoint = f"{self._last_dir}/{STATES_CHECKPOINT}"
        last_states = torch.load(
            last_states_checkpoint, weights_only=False, map_location="cpu"
        )
        training_states.clear()
        training_states.update(last_states)

    # ------------------------------------------------------------- save #

    def _ema_full_state_dict(self, ema):
        """Full CPU state dict of one EMA target (any rank).

        ``nn.Module`` targets are gathered collectively (FSDP shards);
        protocol objects gather themselves (the CPU-offloaded EMA
        returns its weights on rank 0 and None elsewhere - nothing to
        write there anyway).
        """
        if isinstance(ema, nn.Module):
            return get_full_state_dict(ema)
        if hasattr(ema, 'full_state_dict'):
            return ema.full_state_dict()
        raise TypeError(
            f"EMA targets must be nn.Module or implement full_state_dict(), "
            f"got {type(ema).__name__}")

    def _prune_old_checkpoints(self):
        """Delete every checkpoint outside the N numerically largest.

        Runs on rank 0 after the new checkpoint is fully in place, so
        an interrupted prune can leave at most a temporarily larger
        history - never a missing newest checkpoint.  Only numeric
        step folders of this API directory are ever considered (the
        ``*_tmp`` staging folders and non-numeric entries are not
        checkpoints and are left alone).  Pruning is strictly by step
        NUMBER: the training loop saves monotonically increasing
        steps, so the just-written checkpoint is always among the
        kept ones.
        """
        if self.keep_n_latest_checkpoints is None:
            return
        api_root = f"{self.folder}/{self.api_dir}"
        steps = list_checkpoint_steps(api_root)
        # steps[:-N] with len(steps) <= N is [] - nothing to delete.
        stale = steps[:-self.keep_n_latest_checkpoints]
        for step in stale:
            stale_dir = os.path.join(api_root, str(step))
            self.logger.info(
                f'deleting old checkpoint (keeping the '
                f'{self.keep_n_latest_checkpoints} latest): {stale_dir}')
            shutil.rmtree(stale_dir)

    def save(self, step: int, model: nn.Module, emas: list,
             optim: torch.optim.Optimizer, training_states: dict):
        """Atomically write the complete training state of ``step``.

        Every rank participates in the gathers; rank 0 writes the files
        and renames the staging folder into place last, so a crash
        midway can never leave a half-written checkpoint that a resume
        would pick up.
        """
        is_rank_zero = _is_rank_zero()
        new_checkpoint_folder = f"{self.folder}/{self.api_dir}/{step}"

        tmp_checkpoint_folder = new_checkpoint_folder + '_tmp'

        if is_rank_zero:
            os.makedirs(tmp_checkpoint_folder, exist_ok=True)
            states_checkpoint_path = f"{tmp_checkpoint_folder}/{STATES_CHECKPOINT}"
            self.logger.info(f'saving training states: {states_checkpoint_path}')
            torch.save(training_states, states_checkpoint_path)

        model_state_dict = (
            get_model_state_dict(
                model=model,
                options=StateDictOptions(full_state_dict=True, cpu_offload=True),
            ) if self.dcp_api else get_full_state_dict(model)
        )
        if is_rank_zero:
            model_checkpoint_path = f"{tmp_checkpoint_folder}/{MODEL_CHECKPOINT}"
            self.logger.info(f'saving model states: {model_checkpoint_path}')
            torch.save(model_state_dict, model_checkpoint_path)
        del model_state_dict

        for ii, ema in enumerate(emas):
            ema_state_dict = self._ema_full_state_dict(ema)
            if is_rank_zero and ema_state_dict is not None:
                ema_checkpoint_path = f"{tmp_checkpoint_folder}/{EMA_CHECKPOINT}.{ii}"
                self.logger.info(f'saving EMA[{ii}] states: {ema_checkpoint_path}')
                torch.save(ema_state_dict, ema_checkpoint_path)
            del ema_state_dict

        optim_state_dict = (
            get_optimizer_state_dict(
                model=model,
                optimizers=optim,
                options=StateDictOptions(full_state_dict=True, cpu_offload=True),
            ) if self.dcp_api else get_full_optimizer_state_dict(model, optim)
        )
        if is_rank_zero:
            new_optim_checkpoint = f"{tmp_checkpoint_folder}/{OPTIM_CHECKPOINT}"
            self.logger.info(f'saving optimizer states: {new_optim_checkpoint}')
            torch.save(optim_state_dict, new_optim_checkpoint)
        del optim_state_dict

        if is_rank_zero:
            if os.path.exists(new_checkpoint_folder):
                shutil.rmtree(new_checkpoint_folder)
            shutil.move(tmp_checkpoint_folder, new_checkpoint_folder)
            self._prune_old_checkpoints()


def _is_rank_zero() -> bool:
    return not torch.distributed.is_initialized() or \
        torch.distributed.get_rank() == 0
