"""The distributed training loop.

One optimizer step per iteration::

    for step in range(total_training_steps):        # step-based scheduling
        for round in range(grad_accumulation):      # gradient accumulation
            pull (input, target) latents            # rank-strided infinite stream
            t, eps ~ RNG; x_t = (1-t) x0 + t eps    # rectified-flow path
            v = net(x_t, t, image_cond=input)       # two-stream DiT
            loss = || v - (eps - x0) ||^2 (mean)    # velocity matching
            backward (FSDP defers the all-reduce to the last round)
        lr <- warmup-stable-decay schedule
        optimizer.step()
        EMA.update(step)                            # device-resident or CPU-offloaded
        status / checkpoint on their step cadences

Distributed execution is FSDP2 (``fully_shard``) over a
(replicate x shard) device mesh; the transformer blocks are the
sharding granularity.  Gradient accumulation keeps gradients local
until the last backward round (``set_is_last_backward``), so the
reduced gradient is the FSDP-average over ranks of the mean over
accumulation rounds of the per-round losses - i.e. plain data-parallel
semantics.

The loop is fully resumable: the checkpoint stores the model, the EMA,
the optimizer and the training state (step counter, data-stream
position, EMA cadence bookkeeping), and a resumed run continues the
exact sample stream (``InfiniteSampler(start_idx=cur_sample)``) and
the exact schedules.

Scheduling is expressed in TRAINING STEPS everywhere
(``total_training_steps`` / ``status_every_n_steps`` /
``checkpoint_every_n_steps``).
"""

import gc
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Shard

from models import build_velocity_model, model_args_from_config
from training.checkpointer import Checkpointer
from training.dataset import Barra2ShardedDataset
from training.ema import EMA
from training.fsdp_utils import build_device_mesh, install_cpu_fsdp_shims
from training.logger import get_logger
from training.rectified_flow import FlowMatchingLoss, make_time_sampler
from training.sampler import InfiniteSampler

__all__ = ["training_loop", "learning_rate_schedule"]

#: Mixed-precision selectors accepted by :func:`training_loop` (in
#: addition to ``None`` and raw ``torch.dtype`` objects).
_DTYPE_CHOICES = {
    None: None,
    'none': None,
    'bfloat16': torch.bfloat16,
    'float16': torch.float16,
}


def _normalize_dtype(value):
    if value is None:
        return None
    if isinstance(value, torch.dtype):
        if value not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"mixed_precision_dtype must be None, 'bfloat16' or "
                f"'float16', got {value}")
        return value
    key = str(value).lower()
    if key not in _DTYPE_CHOICES:
        raise ValueError(
            f"mixed_precision_dtype must be None, 'bfloat16' or "
            f"'float16', got {value!r}")
    return _DTYPE_CHOICES[key]


#----------------------------------------------------------------------------
# Learning rate schedule: warmup -> stable -> half-cosine decay (WSD).

def learning_rate_schedule(cur_step, total_training_steps, base_lr,
                           warmup_steps=0, decay_steps=None):
    """Warmup-stable-decay schedule with half-cosine decay.

    * ``cur_step < warmup_steps``: linear warmup, reaching the peak at
      the END of the warmup window (step 0 trains at ``base_lr /
      warmup_steps`` - a nonzero first step, never zero).
    * middle: stable at ``base_lr``.
    * last ``decay_steps``: half-cosine decay from ``base_lr`` down to
      0 (``lr = base_lr * (1 + cos(pi * progress)) / 2``), the standard
      WSD decay shape.

    ``decay_steps=None`` decays over the final 10% of the run.  The
    schedule is a pure function of the step - a resumed run lands on
    exactly the value it would have computed without the interruption.

    Raises:
        ValueError: on non-positive total steps or a schedule that does
            not fit the run (warmup + decay longer than the run: the
            stable phase would silently vanish).
    """
    if total_training_steps < 1:
        raise ValueError(
            f"total_training_steps must be >= 1, got {total_training_steps}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    if decay_steps is None:
        decay_steps = max(1, total_training_steps // 10)
    if decay_steps < 1:
        raise ValueError(f"decay_steps must be >= 1 or None, got {decay_steps}")
    if warmup_steps + decay_steps > total_training_steps:
        raise ValueError(
            f"warmup_steps ({warmup_steps}) + decay_steps ({decay_steps}) "
            f"exceed total_training_steps ({total_training_steps})")

    if warmup_steps > 0 and cur_step < warmup_steps:
        return base_lr * (cur_step + 1) / warmup_steps

    decay_start = total_training_steps - decay_steps
    if cur_step < decay_start:
        return base_lr

    progress = (cur_step - decay_start) / decay_steps
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


#----------------------------------------------------------------------------
# Small helpers.

def print0(msg):
    """Log on rank 0 only."""
    if not dist.is_initialized() or dist.get_rank() == 0:
        get_logger(__name__).info(msg)


def set_random_seed(*args):
    """Deterministically seed torch/numpy from the given components.

    Python's hash of an int tuple is unsalted (only str/bytes hashing is
    salted), so the derived seed is identical across processes and
    runs - the reproducibility contract the per-step reseeding below
    relies on.
    """
    seed = hash(args) % (1 << 31)
    torch.manual_seed(seed)
    np.random.seed(seed)


def _init_process_group(device_type: str) -> None:
    """Initialise torch.distributed for this process.

    Under ``torchrun`` (the production path) the environment is already
    prepared.  A bare ``python trainer.py`` gets a single-rank gloo
    group so the loop runs unchanged for smoke tests - every rank query
    in the loop (rank, world size, collectives) keeps its meaning.
    """
    if dist.is_initialized():
        return
    backend = 'nccl' if device_type == 'cuda' else 'gloo'
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        dist.init_process_group(backend)
        return
    import random
    port = random.randint(20000, 60000)
    os.environ.setdefault('MASTER_ADDR', '127.0.0.1')
    os.environ.setdefault('MASTER_PORT', str(port))
    dist.init_process_group(backend, rank=0, world_size=1)


def _shard_transformer_blocks(model, fsdp_kwargs):
    """Apply ``fully_shard`` at transformer-block granularity + the root.

    Every DiT block (the per-mode dual-stream blocks and the shared
    single-stream blocks) becomes its own FSDP unit, then the root model
    wraps whatever remains (embedders, modulation linears, the final
    layer).  Returns the list of FSDP-wrapped modules in wrap order -
    the training loop needs exactly these for
    ``set_is_last_backward`` during gradient accumulation.
    """
    dit = model.dit
    wrapped = []
    for mode_blocks in dit.content_mode_blocks.values():
        for block in mode_blocks:
            fully_shard(block, **fsdp_kwargs)
            wrapped.append(block)
    for block in dit.single_blocks:
        fully_shard(block, **fsdp_kwargs)
        wrapped.append(block)
    fully_shard(model, **fsdp_kwargs)
    wrapped.append(model)
    return wrapped


#----------------------------------------------------------------------------
# Main training loop.

def training_loop(
    run_dir                     = '.',      # Output directory (checkpoints + metrics).
    seed                        = 0,        # Global random seed.
    model_shards                = 2,        # FSDP shard dimension; world size must be a multiple.

    dataset_path                = None,     # Sharded latent training set root (required).
    batch_gpu                   = 2,        # Samples per rank per accumulation round.
    grad_accumulation           = 1,        # Gradient accumulation rounds per step.
    dataloader_num_workers      = 2,        # DataLoader workers per rank (0 = main process).
    dataloader_pin_memory       = True,     # Pin DataLoader memory (CUDA host transfer path).
    dataloader_prefetch_factor  = 2,        # Prefetch batches per worker (None with 0 workers).

    model_hidden                = 128,      # DiT residual-stream width.
    model_heads                 = 4,        # DiT attention heads (head width must be divisible by 8).
    model_depth                 = 2,        # Per-mode (dual-stream) DiT blocks.
    model_depth_single          = 4,        # Shared single-stream DiT blocks.
    model_mlp_ratio             = 3.0,      # MLP width as a multiple of model_hidden.
    model_patch_size            = 2,        # Latent patchify side (must divide the latent grid).
    model_theta                 = 10000.0,  # RoPE base frequency.
    model_time_embed_dim        = 256,      # Sine timestep embedding width.

    loss_time_sampler           = 'logit_normal',  # 'logit_normal' | 'uniform'.
    loss_time_mean              = 0.0,      # logit-normal mean.
    loss_time_std               = 1.0,      # logit-normal std.

    cfg_dropout                 = 0.1,      # Fraction of samples trained WITHOUT the
                                            # variable latent channels (guidance support).
    cfg_drop_channels           = 64,       # Leading conditioning channels zeroed on dropout.

    base_lr                     = 1e-4,     # Peak learning rate (WSD schedule).
    optimizer_betas             = (0.9, 0.99),
    optimizer_eps               = 1e-8,
    lr_warmup_steps             = 0,        # Linear warmup steps.
    lr_decay_steps              = None,     # Half-cosine decay steps (None = final 10%).

    ema_halflife_steps          = 100,      # EMA halflife in steps.
    ema_rampup_ratio            = 0.09,     # Early-training halflife rampup (None = off).
    ema_update_every_n_steps    = 1,        # EMA update cadence (the math compensates).
    ema_cpu_offload             = False,    # Keep the EMA in host memory on rank 0.

    total_training_steps        = 1000,     # Total optimizer steps to train for.
    status_every_n_steps        = 50,       # Report every N steps (None = only the final step).
    checkpoint_every_n_steps    = None,     # Checkpoint every N steps (None = only the final one).
    keep_n_latest_checkpoints   = 5,        # Keep only the N newest checkpoint folders (None = all).

    loss_scaling                = 1,        # Multiplies the per-round loss.
    gradient_checkpointing      = False,    # Per-block activation checkpointing.
    force_finite                = False,    # NaN/Inf gradients -> 0 before the step.
    cudnn_benchmark             = False,    # torch.backends.cudnn.benchmark.
    mixed_precision_dtype       = None,     # None | 'bfloat16' | 'float16'.
    device                      = None,     # torch.device (default: CUDA when available).
):
    """Train the two-stream DiT as a rectified-flow velocity model.

    See the module docstring for the step structure and the distributed
    semantics.  All ``*_nimg``-style image-count scheduling is gone:
    everything is step-based.

    Raises:
        ValueError: for inconsistent settings (missing dataset, a
            schedule that does not fit the run, ...).
    """
    # --- environment ---------------------------------------------------- #
    device = device if device is not None else (
        torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    if device.type == 'cuda':
        # Pin this process to the GPU torchrun assigned it (LOCAL_RANK).
        # Without this every rank's current device stays cuda:0 and the
        # whole world stacks onto one GPU (OOM at model construction for
        # large models, and NCCL ranks that never touch the other cards).
        local_rank = int(os.environ.get('LOCAL_RANK', '0'))
        if local_rank >= torch.cuda.device_count():
            raise RuntimeError(
                f"LOCAL_RANK={local_rank} but only {torch.cuda.device_count()} "
                "CUDA devices are visible - check the launcher's nproc_per_node")
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
    _init_process_group(device.type)
    if device.type == 'cpu':
        # FSDP2 on gloo needs the compatibility shims (see fsdp_utils);
        # inert on CUDA.
        install_cpu_fsdp_shims()

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    num_accumulation_rounds = grad_accumulation
    samples_per_iter = batch_gpu * num_accumulation_rounds * world_size

    # The network must start IDENTICALLY on every rank.  ``fully_shard``
    # does NOT synchronise module states when it shards - it chunks each
    # rank's LOCAL tensors in place - so per-rank randomness during
    # construction would silently violate the HSDP Replicate invariant:
    # every replica group would train a DIFFERENT function, and any
    # gathered full tensor (checkpoints, the CPU-offloaded EMA) would be
    # a mixture of per-rank initialisations.  Everything per-rank (data
    # noise, timestep draws) is re-derived per step below, so the
    # rank-dependent stream starts after the construction.
    set_random_seed(seed)
    torch.backends.cudnn.benchmark = cudnn_benchmark
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False

    if dataset_path is None:
        raise ValueError(
            "dataset_path is required: the sharded latent training set "
            "built by data/scripts/run_build_sharded_training_set.sh")

    # --- dataset (the training set is already latent-encoded) ------------- #
    print0('Loading dataset...')
    dataset_obj = Barra2ShardedDataset(dataset_path)
    print0(f'dataset info: {len(dataset_obj)}, {dataset_obj.dataset_shape}, '
           f'{dataset_obj.var_paths}')
    cond_image, tgt_image, _ = dataset_obj[0]
    cond_channels = int(cond_image.shape[0])
    image_channels = int(tgt_image.shape[0])
    print0(f'target latents: {tuple(tgt_image.shape)}, '
           f'condition latents: {tuple(cond_image.shape)}')

    # --- network ---------------------------------------------------------- #
    model_args = model_args_from_config(
        image_channels=image_channels, cond_channels=cond_channels,
        hidden=model_hidden, heads=model_heads, depth=model_depth,
        depth_single=model_depth_single, mlp_ratio=model_mlp_ratio,
        patch_size=model_patch_size, theta=model_theta,
        time_embed_dim=model_time_embed_dim)

    print0('Constructing network...')
    net = build_velocity_model(model_args).to(device)
    if gradient_checkpointing:
        # Activation checkpointing must be enabled BEFORE the EMA copy /
        # FSDP wrapping so every derived module sees the same mode; the
        # flag is a plain attribute (never in the state dict) and only
        # acts while gradients are being recorded.
        net.dit.set_gradient_checkpointing(True)
        print0('gradient checkpointing: enabled (per-block, use_reentrant=False)')
    ema = EMA(net, halflife_steps=ema_halflife_steps,
              rampup_ratio=ema_rampup_ratio,
              update_every_n_steps=ema_update_every_n_steps,
              cpu_offload=ema_cpu_offload)

    # --- FSDP sharding at transformer-block granularity --------------------- #
    device_type = device.type
    device_mesh = build_device_mesh(world_size, model_shards, device_type)
    print0(f'device mesh: {device_mesh}')
    fsdp_kwargs = {'mesh': device_mesh}

    fsdp_modules = _shard_transformer_blocks(net, fsdp_kwargs)
    if ema.module is not None:
        # The device-resident EMA copy is sharded exactly like the
        # training network so the per-parameter lerp stays a local op.
        # It never runs a forward or a backward, so it never joins the
        # set_is_last_backward bookkeeping below.
        ema.module.to(device)
        _shard_transformer_blocks(ema.module, fsdp_kwargs)

    for model, label in [(net, 'net')] + \
            ([(ema.module, 'ema')] if ema.module is not None else []):
        num_params = sum(p.numel() for p in model.parameters())
        for param in model.parameters():
            assert isinstance(param, DTensor), \
                f'{label}: fully_shard must turn every parameter into a DTensor'
            assert param.placements[-1] == Shard(0), \
                f'{label}: parameters must be sharded on the last mesh dim'
        print0(f'{label}: {num_params} parameters, sharded; '
               f'placements[0] = {next(model.parameters()).placements}')

    net.train().requires_grad_(True)
    if ema.module is not None:
        ema.module.eval().requires_grad_(False)

    # The rank-dependent RNG stream (the per-step reseeding below fully
    # determines the noise/timestep draws; the data order is seeded
    # inside the sampler).
    set_random_seed(seed, rank)

    # --- loss, optimizer, schedules ----------------------------------------- #
    if loss_time_sampler == 'logit_normal':
        time_sampler = make_time_sampler(
            'logit_normal', mean=loss_time_mean, std=loss_time_std)
    else:
        # the uniform sampler has no distribution parameters
        time_sampler = make_time_sampler(loss_time_sampler)
    loss_fn = FlowMatchingLoss(time_sampler=time_sampler, reduction='mean')
    optimizer = torch.optim.Adam(net.parameters(), lr=base_lr,
                                 betas=tuple(optimizer_betas),
                                 eps=optimizer_eps)

    # --- training state + checkpoint restore -------------------------------- #
    os.makedirs(run_dir, exist_ok=True)
    state = dict(cur_step=0, cur_sample=0, model_args=dict(model_args))
    checkpoint = Checkpointer(run_dir, False,
                              keep_n_latest_checkpoints=keep_n_latest_checkpoints)
    if not checkpoint.is_empty():
        checkpoint.load(model=net, emas=[ema], optim=optimizer,
                        training_states=state)
        if state['model_args'] != model_args:
            raise ValueError(
                f"the checkpoint's network architecture "
                f"({state['model_args']}) does not match this run's "
                f"configuration ({model_args}); resuming into a different "
                "architecture silently evaluates the wrong function")
        print0(f"resumed from checkpoint step {checkpoint.last_training_time}")

    start_step = state['cur_step']
    stop_at_step = total_training_steps
    if start_step >= stop_at_step:
        print0(f'nothing to train: the checkpoint is already at step '
               f'{start_step} of the requested {stop_at_step} - '
               'increase total_training_steps to continue')
        dist.barrier()
        dist.destroy_process_group()
        return
    print0(f'Training from step {start_step} to step {stop_at_step} '
           f'({num_accumulation_rounds} accumulation rounds x batch_gpu '
           f'{batch_gpu} x {world_size} ranks = {samples_per_iter} samples/step):')

    # --- mixed precision ------------------------------------------------------ #
    amp_dtype = _normalize_dtype(mixed_precision_dtype)
    amp_enabled = amp_dtype is not None
    scaler = None
    if amp_dtype == torch.float16:
        # Both CUDA and CPU support fp16 autocast; the gradient scaler is
        # bound to the actual device (on CUDA this is the classic
        # GradScaler("cuda") + autocast combination).
        scaler = torch.amp.GradScaler(device.type, enabled=True)
        print0(f'mixed precision: float16 autocast + gradient scaler')
    elif amp_dtype == torch.bfloat16:
        print0('mixed precision: bfloat16 autocast')

    # --- data stream ----------------------------------------------------------- #
    dataset_sampler = InfiniteSampler(dataset=dataset_obj, rank=rank,
                                      num_replicas=world_size,
                                      seed=seed,
                                      start_idx=state['cur_sample'])
    pin_memory = bool(dataloader_pin_memory) and torch.cuda.is_available()
    prefetch_factor = dataloader_prefetch_factor
    if dataloader_num_workers == 0:
        prefetch_factor = None
    dataset_iterator = iter(torch.utils.data.DataLoader(
        dataset=dataset_obj, sampler=dataset_sampler, batch_size=batch_gpu,
        num_workers=dataloader_num_workers, pin_memory=pin_memory,
        prefetch_factor=prefetch_factor))

    # The per-round gradient contribution: the loss of one round enters
    # the accumulated gradient as loss * loss_scaling / rounds, and FSDP
    # averages the accumulated gradient over all ranks - so the step's
    # gradient is the data-parallel mean over ranks of the mean over
    # rounds (times loss_scaling).
    round_scale = loss_scaling / num_accumulation_rounds

    metrics_path = os.path.join(run_dir, 'metrics.jsonl')
    if rank == 0 and start_step == 0:
        with open(metrics_path, 'w'):
            pass  # a fresh run truncates a stale log; a resume appends

    def _report(lr, loss_value, step):
        """Mean the loss over ranks and log + append the metrics line."""
        loss_t = torch.tensor([float(loss_value)], device=device)
        if world_size > 1:
            dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
            loss_t /= world_size
        mean_loss = loss_t.item()
        msg = f'{step}/{total_training_steps}, lr={lr:.5f}, loss={mean_loss:.5f}'
        print0(msg)
        if rank == 0:
            with open(metrics_path, 'a') as f:
                f.write(json.dumps(dict(step=step, lr=lr, loss=mean_loss)) + '\n')
        if math.isnan(mean_loss):
            raise RuntimeError(
                f'loss is NaN at step {step} - aborting instead of writing '
                'a poisoned checkpoint')

    prev_status_time = time.time()

    # --- the loop ----------------------------------------------------------------- #
    while state['cur_step'] < stop_at_step:
        step = state['cur_step']
        # One seed per (run seed, rank, step): the noise/timestep draws of
        # a step are reproducible, differ across ranks, and a resumed run
        # re-derives them exactly.
        set_random_seed(seed, rank, step)

        last_loss = None
        for round_idx in range(num_accumulation_rounds):
            is_last_backward = round_idx == num_accumulation_rounds - 1
            for module in fsdp_modules:
                module.set_is_last_backward(is_last_backward)

            inp_images, tgt_images, _ = next(dataset_iterator)
            inp_images = inp_images.to(device)
            tgt_images = tgt_images.to(device)

            # Classifier-free-guidance support: a random subset of samples
            # trains with the variable latents zeroed, so the network
            # learns the unconditional path the guided sampler interpolates.
            if cfg_dropout > 0:
                drop_mask = (torch.rand(inp_images.shape[0], device=device)
                             < cfg_dropout)
                if drop_mask.any():
                    inp_images = inp_images.clone()
                    inp_images[drop_mask, :cfg_drop_channels] = 0

            with torch.autocast(device_type=device.type, dtype=amp_dtype,
                                enabled=amp_enabled):
                loss = loss_fn(net, tgt_images,
                               model_kwargs=dict(image_cond=inp_images))
            last_loss = loss.detach()
            loss = loss * round_scale
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

        # Learning rate (WSD schedule) and the optimizer step.
        lr = learning_rate_schedule(step, total_training_steps, base_lr,
                                    warmup_steps=lr_warmup_steps,
                                    decay_steps=lr_decay_steps)
        for g in optimizer.param_groups:
            g['lr'] = lr

        if scaler is not None and force_finite:
            # gradients must be unscaled before the NaN/Inf scrub for the
            # scrub to see their true magnitudes
            scaler.unscale_(optimizer)
        if force_finite:
            for param in net.parameters():
                if param.grad is not None:
                    torch.nan_to_num_(param.grad, nan=0, posinf=0, neginf=0)

        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad()

        # Advance the training state and the EMA.
        state['cur_step'] = step + 1
        state['cur_sample'] += samples_per_iter
        ema.update(state['cur_step'])

        # Status / checkpoint cadences (step-based).
        done = state['cur_step'] >= stop_at_step
        if (status_every_n_steps is not None
                and (done or state['cur_step'] % status_every_n_steps == 0)):
            now = time.time()
            print0(f'    ({now - prev_status_time:.1f}s since last status)')
            prev_status_time = now
            _report(lr, last_loss, state['cur_step'])
        elif done:
            _report(lr, last_loss, state['cur_step'])

        if ((checkpoint_every_n_steps is not None
                and state['cur_step'] % checkpoint_every_n_steps == 0)
                or done):
            state['ema_state'] = ema.state_dict()
            checkpoint.save(step=state['cur_step'], model=net, emas=[ema],
                            optim=optimizer, training_states=state)
            gc.collect()

    print0(f'training complete: {state["cur_step"]} steps')
    dist.barrier()
    dist.destroy_process_group()
