"""The trainer configuration model and its config-file loader.

A training run is described by exactly ONE data structure,
:class:`TrainerConfig`:

* the trainer CLI (:mod:`trainer`) loads an optional Python config file
  through :func:`load_config` and then applies command-line overrides on
  top of it (CLI wins - see ``run_trainer.sh``);
* the validated config is passed field-by-field to
  :func:`training.training_loop.training_loop`.

Config files are plain Python modules that must export a
``build_config() -> TrainerConfig`` factory.  They may live anywhere on
the filesystem: the loader puts this codebase on ``sys.path`` first, so
``from configs.config import TrainerConfig`` resolves to THIS module
even when the file sits outside the repository.

Example::

    # my_run.py
    from configs.config import TrainerConfig

    def build_config() -> TrainerConfig:
        return TrainerConfig(
            dataset_path="/scratch/.../barra2_training_data",
            run_dir="/scratch/.../runs/00000-dit-flow",
            total_training_steps=200_000,
            base_lr=1e-4,
        )
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = ["TrainerConfig", "load_config"]

#: Mixed-precision selectors.  ``"none"`` keeps full float32 training;
#: ``"bfloat16"`` runs the forward/backward under ``torch.autocast``;
#: ``"float16"`` additionally wraps the optimisation in a
#: ``torch.amp.GradScaler``.
MIXED_PRECISION_CHOICES = ("none", "bfloat16", "float16")


class TrainerConfig(BaseModel):
    """Every setting of a training run (the training-loop parameters).

    Field groups mirror the training loop's parameters; the field
    descriptions are the single source of truth for both ``--help`` and
    the config-file author.
    """

    model_config = ConfigDict(extra="forbid")

    # ------------------------------------------------------------- run ---
    run_dir: str = Field(
        default=".", description="Output directory: checkpoints land in "
        "<run_dir>/dtensor_api/<step>/, the step/loss log in "
        "<run_dir>/metrics.jsonl.")
    seed: int = Field(
        default=0, description="Global random seed. The per-rank and "
        "per-step seeds derive from it deterministically.")
    model_shards: int = Field(
        default=2, description="Number of model shards (the FSDP 'shard' "
        "mesh dimension). The world size must be a multiple of it; the "
        "remaining ranks replicate (2x2 mesh = 4 processes).")

    # ------------------------------------------------------------- data ---
    dataset_path: Optional[str] = Field(
        default=None, description="Root of the sharded latent training "
        "set (the output of data/scripts/run_build_sharded_training_set.sh): "
        "<path>/data/<var>.<seed>.zarr.zip shards plus <path>/stats/. "
        "Required - there is no default training set.")
    batch_gpu: int = Field(
        default=2, ge=1, description="Samples consumed per rank per "
        "accumulation round.")
    grad_accumulation: int = Field(
        default=1, ge=1, description="Gradient accumulation rounds per "
        "optimizer step. Gradients are averaged over the rounds.")
    dataloader_num_workers: int = Field(
        default=2, ge=0, description="DataLoader worker processes per "
        "rank (0 = load in the main process).")
    dataloader_pin_memory: bool = Field(
        default=True, description="Pin the DataLoader's CPU tensors "
        "(useful with CUDA host transfers; ignored on CPU-only runs).")
    dataloader_prefetch_factor: Optional[int] = Field(
        default=2, description="DataLoader prefetch batches per worker "
        "(must be None when num_workers == 0).")

    # ----------------------------------------------------------- model ---
    model_hidden: int = Field(
        default=128, ge=8, description="DiT residual-stream width. Must "
        "satisfy model_hidden % model_heads == 0 and "
        "(model_hidden // model_heads) % 8 == 0 (RoPE axis split).")
    model_heads: int = Field(
        default=4, ge=1, description="DiT attention heads.")
    model_depth: int = Field(
        default=2, ge=1, description="Per-mode (dual-stream) DiT blocks "
        "per token mode.")
    model_depth_single: int = Field(
        default=4, ge=1, description="Shared single-stream DiT blocks.")
    model_mlp_ratio: float = Field(
        default=3.0, gt=0, description="MLP hidden width as a multiple "
        "of model_hidden.")
    model_patch_size: int = Field(
        default=2, ge=1, description="Latent-space patchify side: one "
        "DiT token carries a patch_size x patch_size patch of every "
        "channel. Must divide the latent height/width.")
    model_theta: float = Field(
        default=10000.0, gt=1, description="RoPE base frequency.")
    model_time_embed_dim: int = Field(
        default=256, description="Width of the sine timestep embedding "
        "(must be even).")

    # ------------------------------------------------------------ loss ---
    loss_time_sampler: Literal["logit_normal", "uniform"] = Field(
        default="logit_normal", description="Training timestep "
        "distribution: 'logit_normal' (t = sigmoid(N(mean, std^2)), the "
        "strong default) or 'uniform' (t ~ U[0, 1)).")
    loss_time_mean: float = Field(
        default=0.0, description="logit-normal mean (ignored for "
        "'uniform').")
    loss_time_std: float = Field(
        default=1.0, ge=0, description="logit-normal standard deviation "
        "(ignored for 'uniform').")

    # ------------------------------------------------------- optimizer ---
    base_lr: float = Field(
        default=1e-4, gt=0, description="Peak learning rate of the "
        "warmup-stable-decay schedule.")
    optimizer_betas: Tuple[float, float] = Field(
        default=(0.9, 0.99), description="Adam beta1/beta2.")
    optimizer_eps: float = Field(
        default=1e-8, gt=0, description="Adam epsilon.")

    # ------------------------------------------------ lr schedule (WSD) ---
    lr_warmup_steps: int = Field(
        default=0, ge=0, description="Linear warmup steps before the "
        "stable phase (0 = start at the peak learning rate).")
    lr_decay_steps: Optional[int] = Field(
        default=None, description="Half-cosine decay steps at the end of "
        "training (None = 10% of total_training_steps). The schedule is "
        "warmup -> stable -> half-cosine decay to 0.")

    # -------------------------------------------------------------- EMA ---
    ema_halflife_steps: int = Field(
        default=100, ge=1, description="EMA halflife in optimizer steps: "
        "after this many steps a weight difference has decayed to half "
        "its size (the update cadence is accounted for, so this is "
        "independent of ema_update_every_n_steps).")
    ema_rampup_ratio: Optional[float] = Field(
        default=0.09, description="Early-training EMA rampup: the "
        "effective halflife grows linearly as min(ema_halflife_steps, "
        "step * ema_rampup_ratio) while training is young (the classic "
        "unbiased-start behaviour). None disables the rampup.")
    ema_update_every_n_steps: int = Field(
        default=1, ge=1, description="Perform an EMA update every N "
        "optimizer steps (the EMA math compensates for the cadence; "
        "values > 1 make the CPU-offloaded update affordable).")
    ema_cpu_offload: bool = Field(
        default=False, description="Keep the EMA weights in host memory "
        "on rank 0 only (saves GPU memory; every update gathers the "
        "sharded model weights to the CPU). False keeps a full EMA copy "
        "on the training device.")

    # -------------------------------------------- length and cadence ----
    total_training_steps: int = Field(
        default=1000, ge=1, description="Total optimizer steps to train "
        "for (the run resumes from the checkpoint and stops here).")
    status_every_n_steps: Optional[int] = Field(
        default=50, description="Log step/lr/loss and append to "
        "metrics.jsonl every N steps (None disables periodic status).")
    checkpoint_every_n_steps: Optional[int] = Field(
        default=None, description="Save a full checkpoint every N steps "
        "(None = only the final checkpoint).")
    keep_n_latest_checkpoints: Optional[int] = Field(
        default=5, ge=1, description="After each save, keep only the N "
        "checkpoints with the numerically largest step numbers and delete "
        "the older ones (None = keep every checkpoint). Checkpoints hold "
        "full state dicts (multiple GB each), so an unbounded history "
        "eventually exhausts the output filesystem.")

    # --------------------------------------------------------- numerics ---
    loss_scaling: float = Field(
        default=1.0, gt=0, description="Multiplies the per-round "
        "loss before backward (the per-round gradient is additionally "
        "divided by grad_accumulation, so the accumulated gradient is "
        "the FSDP-average of the per-round mean losses; raise this only "
        "for loss-shape experiments).")
    gradient_checkpointing: bool = Field(
        default=False, description="Run every transformer block under "
        "torch.utils.checkpoint(use_reentrant=False): activations are "
        "recomputed during backward, trading ~one extra block forward "
        "for a large activation-memory reduction (needed for large "
        "models / per-GPU batches that would otherwise OOM). Inference "
        "and no-grad forwards are unaffected.")
    force_finite: bool = Field(
        default=False, description="Replace NaN/Inf gradients by 0 "
        "before the optimizer step (off by default: hiding diverging "
        "gradients turns a loud failure into silent garbage).")
    cudnn_benchmark: bool = Field(
        default=False, description="Enable torch.backends.cudnn.benchmark "
        "(input shapes change with the tile grid, so the default is off).")
    mixed_precision_dtype: Optional[Literal["bfloat16", "float16"]] = Field(
        default=None, description="Mixed precision: None = full float32; "
        "'bfloat16' = autocast; 'float16' = autocast + gradient scaler.")

    # ------------------------------------------------------------------ #

    @field_validator("lr_decay_steps")
    @classmethod
    def _decay_positive(cls, value: Optional[int]) -> Optional[int]:
        if value is not None and value < 1:
            raise ValueError(f"lr_decay_steps must be >= 1, got {value}")
        return value

    def effective_decay_steps(self) -> int:
        """The decay-window length: lr_decay_steps, or 10% of the run."""
        if self.lr_decay_steps is None:
            return max(1, self.total_training_steps // 10)
        return self.lr_decay_steps

    def validate_schedule(self) -> None:
        """Fail loud on impossible schedules (never clip silently)."""
        warmup = self.lr_warmup_steps
        decay = self.effective_decay_steps()
        total = self.total_training_steps
        if warmup + decay > total:
            raise ValueError(
                f"lr_warmup_steps ({warmup}) + lr_decay_steps ({decay}) "
                f"exceed total_training_steps ({total}); the stable phase "
                "would be empty.")
        if self.ema_update_every_n_steps > self.total_training_steps:
            raise ValueError(
                f"ema_update_every_n_steps "
                f"({self.ema_update_every_n_steps}) exceeds "
                f"total_training_steps ({self.total_training_steps}); the "
                "EMA would never update.")


# ---------------------------------------------------------------------------
# Config-file loading
# ---------------------------------------------------------------------------


def _ensure_codebase_importable() -> None:
    """Make ``import configs.config`` work for a file outside this repo.

    The config file lives anywhere; the repo root (this file's parent's
    parent) is prepended to ``sys.path`` so the ``configs`` package
    resolves to THIS codebase, and a plain ``import config`` is aliased
    to the same module for short-form imports.
    """
    codebase_root = Path(__file__).resolve().parents[1]
    if str(codebase_root) not in sys.path:
        sys.path.insert(0, str(codebase_root))
    import configs  # noqa: F401  (registers the package in sys.modules)
    if "config" not in sys.modules:
        sys.modules["config"] = sys.modules[__name__]


def load_config(config_file: str) -> TrainerConfig:
    """Load a Python config file and return its validated TrainerConfig.

    The file must define ``build_config() -> TrainerConfig``.  It may
    live outside this repository: the loader first makes this codebase
    importable (see :func:`_ensure_codebase_importable`), then executes
    the file as its own module.

    Raises:
        RuntimeError: if the file cannot be loaded as a Python module.
        TypeError: if ``build_config()`` is missing or does not return
            a :class:`TrainerConfig`.
    """
    path = Path(config_file)
    if not path.is_file():
        raise RuntimeError(f"config file not found: {config_file}")

    _ensure_codebase_importable()

    # A unique synthetic module name: the file must not shadow or be
    # shadowed by any real module (two config files, or a file called
    # config.py, would otherwise collide in sys.modules).
    spec = importlib.util.spec_from_file_location(
        f"_barradiff_config_{path.stem}_{id(path)}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {config_file}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    factory = getattr(module, "build_config", None)
    if not callable(factory):
        raise TypeError(
            f"{config_file} must define a build_config() -> TrainerConfig "
            "factory function")

    cfg = factory()
    if not isinstance(cfg, TrainerConfig):
        raise TypeError(
            f"build_config() must return a TrainerConfig, got "
            f"{type(cfg).__name__}")
    cfg.validate_schedule()
    return cfg
