"""Training-loop utilities for the DiT super-resolution task.

Shared by the DiT training tests and the example so the two cannot drift:
the exact loop that the convergence assertions run is the loop the example
demonstrates. Everything here is a *consumer* of the libraries - the DiT
provides the velocity model, ``rectified_flow`` provides the loss, and
this module owns only the training procedure (data loading, AdamW, the
WSD learning-rate schedule, the step loop, diagnostics).

Contents:

* :class:`WSDSchedule` - Warmup-Stable-Decay learning-rate schedule
  (linear warmup, constant stable phase, cosine decay to ``final_lr``).
* :func:`super_resolution_data` - (images, conditions) tensors + a
  seeded DataLoader over the synthetic fixture set.
* :func:`train_superresolution` - the rectified-flow training loop;
  returns the loss history and per-step gradient norms (the diagnostics
  the stability assertions and the example's logging use).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from training.rectified_flow import EulerSolver, RectifiedFlow, TimeSampler, UniformTimeSampler

__all__ = ["WSDSchedule", "super_resolution_data", "train_superresolution",
           "sample_superresolution", "TrainResult"]


@dataclass(frozen=True)
class WSDSchedule:
    """Warmup-Stable-Decay learning-rate schedule.

    ``lr(step)`` for ``step`` in ``[0, total_steps]``:

    * linear warmup ``0 -> peak_lr`` over ``[0, warmup_steps)``
      (``lr(0) = 0``, ``lr(warmup_steps) = peak_lr``);
    * constant ``peak_lr`` over ``[warmup_steps, stable_steps)``;
    * cosine decay ``peak_lr -> final_lr`` over
      ``[stable_steps, total_steps]`` (``lr(total_steps) = final_lr``).

    The shape exists to make from-scratch training stable *without*
    per-run tuning: the warmup protects the zero-init cascade's first
    steps (gates open while the optimizer state is still cold), the
    stable phase does the bulk of the learning at full speed, and the
    decay phase anneals the residual noise floor - the standard
    large-model recipe, expressible with one peak value.

    Raises:
        ValueError: on non-positive/non-integer steps or lr, on
            ``warmup_steps > stable_steps``, or on
            ``stable_steps > total_steps``.
    """

    peak_lr: float
    total_steps: int
    warmup_steps: int = 0
    stable_steps: Optional[int] = None  # defaults to 60% of total_steps
    final_lr: float = 0.0
    stable_end: int = field(init=False, default=0)  # resolved in __post_init__

    def __post_init__(self) -> None:
        if not isinstance(self.total_steps, int) or isinstance(self.total_steps, bool) \
                or self.total_steps <= 0:
            raise ValueError(f"total_steps must be a positive integer, got {self.total_steps!r}.")
        if not isinstance(self.warmup_steps, int) or isinstance(self.warmup_steps, bool) \
                or self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be a non-negative integer, got {self.warmup_steps!r}.")
        if not isinstance(self.peak_lr, (int, float)) or isinstance(self.peak_lr, bool) \
                or self.peak_lr <= 0:
            raise ValueError(f"peak_lr must be a positive real, got {self.peak_lr!r}.")
        if not isinstance(self.final_lr, (int, float)) or isinstance(self.final_lr, bool) \
                or self.final_lr < 0:
            raise ValueError(f"final_lr must be a non-negative real, got {self.final_lr!r}.")
        if self.final_lr > self.peak_lr:
            raise ValueError(
                f"final_lr ({self.final_lr}) must not exceed peak_lr ({self.peak_lr})."
            )
        if self.stable_steps is None:
            stable = int(0.6 * self.total_steps)
        else:
            if not isinstance(self.stable_steps, int) or isinstance(self.stable_steps, bool):
                raise ValueError(f"stable_steps must be an integer, got {self.stable_steps!r}.")
            stable = self.stable_steps
        if not (self.warmup_steps <= stable <= self.total_steps):
            raise ValueError(
                f"requires warmup_steps ({self.warmup_steps}) <= stable_steps "
                f"({stable}) <= total_steps ({self.total_steps})."
            )
        object.__setattr__(self, "stable_end", stable)

    def lr(self, step: int) -> float:
        """The learning rate at optimizer step ``step`` (0-indexed;
        ``step`` may equal ``total_steps``, the schedule's end)."""
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            raise ValueError(f"step must be a non-negative integer, got {step!r}.")
        if step > self.total_steps:
            raise ValueError(f"step {step} is beyond the schedule ({self.total_steps}).")
        if step < self.warmup_steps:
            return self.peak_lr * step / self.warmup_steps
        if step < self.stable_end:
            return self.peak_lr
        span = self.total_steps - self.stable_end
        if span == 0:
            return self.final_lr
        progress = (step - self.stable_end) / span
        return self.final_lr + (self.peak_lr - self.final_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def super_resolution_data(num_samples: int = 1000, seed: int = 0, batch_size: int = 32,
                          loader_seed: int = 1) -> tuple[Tensor, Tensor, DataLoader]:
    """The synthetic super-resolution set and a seeded DataLoader.

    Returns (images [N, C, H, W], conditions [N, C, H, W], loader) where
    the conditions are :func:`lowres_cond` of the images (nearest x4
    down, bilinear up). The loader shuffles with its own seeded generator
    so runs are reproducible independently of the training randomness.
    """
    from fixtures.synthetic_images import generate_dataset, lowres_cond

    images = generate_dataset(num_samples=num_samples, seed=seed)
    conditions = lowres_cond(images)
    loader = DataLoader(
        TensorDataset(images, conditions),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(loader_seed),
    )
    return images, conditions, loader


@dataclass
class TrainResult:
    """Per-step diagnostics of a training run (all plain floats/lists so
    they can be asserted on and logged without holding the graph)."""

    losses: list[float] = field(default_factory=list)      # per-step batch loss
    grad_norms: list[float] = field(default_factory=list)  # per-step total grad norm
    max_activations: list[float] = field(default_factory=list)  # per-step max |block output|
    lr_schedule: WSDSchedule = None  # type: ignore[assignment]


def train_superresolution(
    model: nn.Module,
    images: Tensor,
    conditions: Tensor,
    *,
    total_steps: int,
    peak_lr: float = 3e-3,
    warmup_steps: int = 25,
    stable_steps: Optional[int] = None,
    final_lr: float = 1e-5,
    batch_size: int = 64,
    weight_decay: float = 0.01,
    betas: Sequence[float] = (0.9, 0.95),
    time_sampler: Optional[TimeSampler] = None,
    seed: int = 0,
    log_every: int = 0,
    log=print,
) -> TrainResult:
    """Rectified-flow training of ``model`` on (image, condition) pairs.

    One step: sample ``t`` and ``eps`` (seeded generator), build
    ``x_t = (1-t) x0 + t eps`` and the target ``eps - x0`` via
    ``rectified_flow``, regress the conditioned velocity, AdamW update
    under the WSD schedule. No gradient clipping and no EMA by design:
    the assertions in the training tests (finite bounded gradients,
    monotone convergence) are the checks that the model is *naturally*
    stable - clipping here would hide exactly what those tests exist to
    catch.

    Args:
        model: an :class:`dit.velocity.ImageVelocityModel` (or any
            callable with its contract).
        images, conditions: the training tensors [N, C, H, W].
        total_steps, peak_lr, warmup_steps, stable_steps, final_lr: the
            WSD schedule (see :class:`WSDSchedule`).
        batch_size, weight_decay, betas: the AdamW setup.
        time_sampler: the timestep distribution. Defaults to
            :class:`UniformTimeSampler` - a measured, principled choice
            for this task: the conditioning makes the target velocity
            ``v* = (x_t - x0)/t`` *deterministic* given ``(x_t, t, cond)``,
            so there is no posterior-variance reason to down-weight the
            endpoints (the logit-normal's mid-t emphasis exists for
            stochastic targets), and the ODE sampler evaluates exactly
            the under-covered endpoints: uniform-t training measured ~30%
            better sampled MSE than the facade's logit-normal default.
        seed: seeds both the loader shuffle and the noise/time draws.
        log_every: if positive, log progress every N steps via ``log``.

    Returns:
        :class:`TrainResult` with per-step losses, gradient norms and
        max block activations.
    """
    device = next(model.parameters()).device
    images = images.to(device)
    conditions = conditions.to(device)
    rf = RectifiedFlow(time_sampler=time_sampler or UniformTimeSampler())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=peak_lr, betas=tuple(betas), weight_decay=weight_decay
    )
    schedule = WSDSchedule(peak_lr, total_steps, warmup_steps, stable_steps, final_lr)
    loader = DataLoader(
        TensorDataset(images, conditions),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    # The flow RNG must live on the DATA's device: randn/rand with a
    # CPU generator and a CUDA tensor raises ("Expected a 'cuda' device
    # type for generator").  The loader's shuffle generator above stays
    # CPU-side (DataLoader sampling is host-side).
    flow_rng = torch.Generator(device=device).manual_seed(seed + 1)

    # instrumentation: max |block output| tracks residual-stream growth
    block_outputs: list[Tensor] = []

    def _hook(_module, _inputs, output):
        block_outputs.append(output.detach())

    handles = [b.register_forward_hook(_hook) for b in _dit_blocks(model)]
    result = TrainResult(lr_schedule=schedule)

    model.train()
    step = 0
    while step < total_steps:
        for x0, cond in loader:
            if step >= total_steps:
                break
            for group in optimizer.param_groups:
                group["lr"] = schedule.lr(step)
            sample = rf.training_sample(x0, generator=flow_rng)
            pred = model(sample.xt, sample.t, image_cond=cond)
            loss = rf.loss(pred, sample.target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            grads = [p.grad for p in model.parameters() if p.grad is not None]
            total = torch.sqrt(sum(g.square().sum() for g in grads))
            result.grad_norms.append(float(total))
            result.max_activations.append(
                max(float(t.abs().max()) for t in block_outputs) if block_outputs else 0.0
            )
            block_outputs.clear()

            optimizer.step()
            result.losses.append(float(loss.detach()))
            if log_every and step % log_every == 0:
                log(f"step {step:4d} lr {schedule.lr(step):.2e} loss {result.losses[-1]:.4f} "
                    f"grad_norm {result.grad_norms[-1]:.2f} max_act {result.max_activations[-1]:.2f}")
            step += 1
    for handle in handles:
        handle.remove()
    return result


def _dit_blocks(model: nn.Module) -> list[nn.Module]:
    """The transformer blocks of a wrapped DiT (for the activation hook)."""
    blocks: list[nn.Module] = []
    dit = getattr(model, "dit", model)
    if isinstance(dit, nn.ModuleDict) or hasattr(dit, "content_mode_blocks"):
        for m in getattr(dit, "content_mode_blocks", {}).values():
            blocks.extend(m)
        blocks.extend(getattr(dit, "single_blocks", []))
    return blocks


def sample_superresolution(model: nn.Module, conditions: Tensor,
                           *, num_steps: int = 25, seed: int = 123) -> Tensor:
    """Euler-sample super-resolved images for the given conditions.

    Draws ``N(0, I)`` noise (seeded generator - the reproducibility
    contract of the training side) and integrates the learned velocity
    field from ``t = 1`` down to ``t = 0`` with the solver. 25 steps are
    enough for this task: the conditioned target field is deterministic,
    so the learned ODE is nearly straight and measured sampled quality
    is flat in step count (and in the SD3 shift) beyond ~25 steps.

    Args:
        model: the trained velocity model.
        conditions: [K, C, H, W] low-resolution conditions.
        num_steps: Euler steps.
        seed: noise seed.

    Returns:
        Sampled images [K, C, H, W] on the conditions' device/dtype.
    """
    device, dtype = conditions.device, conditions.dtype
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(conditions.shape, generator=generator).to(device=device, dtype=dtype)
    solver = EulerSolver(num_steps=num_steps)
    was_training = model.training
    model.eval()
    try:
        samples = solver.sample(model, x=noise, model_kwargs={"image_cond": conditions})
    finally:
        model.train(was_training)
    return samples
