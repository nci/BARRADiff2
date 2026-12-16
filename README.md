# BARRADiff2

ERA5 → BARRA-C2 statistical downscaling with **rectified flow
matching** and a **two-stream Diffusion Transformer (DiT)**.

[Technical report](tech_report.pdf)

## Overview

The model is a conditional flow-matching DiT: a velocity field
``v(x_t, t | cond)`` of the rectified-flow ODE, trained so that
integrating from pure noise (``t = 1``) to data (``t = 0``) maps
Gaussian latents to target BARRA-C2 fields conditioned on the
coarse-resolution ERA5 input.  For a training sample
``inp_images, tgt_images = ...`` the DiT's *image* stream receives
``tgt_images`` (64-channel target latents) and the *cond* stream
receives ``inp_images`` (192-channel conditioning latents: the ERA5
variable plus the ``orog`` and ``sftlf`` fields, each encoded by the
continuous VAE).

* **Training** (`trainer.py` → `training/training_loop.py`): step-based
  scheduling, a warmup-stable-decay learning rate with half-cosine
  decay, FSDP2 sharding at transformer-block granularity over a
  `(replicate x shard)` device mesh, gradient accumulation with
  deferred reduction, an EMA of the weights (device-resident or
  CPU-offloaded on rank 0), optional mixed precision
  (`bfloat16` autocast or `float16` autocast + gradient scaler), and
  optional per-block gradient (activation) checkpointing for models
  whose activations would not otherwise fit.  Under torchrun each
  rank pins itself to the GPU named by `LOCAL_RANK` before the
  process group starts.  Fully resumable: checkpoints store the model,
  EMA, optimizer and the training state (step counter, data-stream
  position, EMA cadence).
* **Inference** (`inference.py`): rebuilds the network from the
  architecture recorded in the checkpoint (EMA weights by default),
  encodes the domain's tiles exactly like the training-set builder,
  integrates the ODE with Euler or Heun (SD3-style timestep shift,
  classifier-free guidance), decodes through the VAE + optimal codec
  and blends the tiles into the full-domain prediction.
* **Data** (`data/`): the self-contained training-data pipeline that
  builds sharded latent training sets from ERA5/BARRA-C2 netCDF trees
  (VAE encode + per-field optimal codec + pooled running statistics).

## Layout

```
trainer.py               # training CLI: config file + CLI overrides -> training loop
inference.py             # inference CLI: flow sampler, tiled generation, checkpoint loading
run_trainer.sh           # distributed launcher (torchrun; multi-node mpirun wrapper included)
run_inference.sh         # inference launcher

configs/                 # TrainerConfig (pydantic) + load_config(); example_config.py
                           <more files ...>

models/                  # builder.py (build_velocity_model, model_args_from_config)
  dit/                   # the two-stream DiT: dit.py, velocity.py, packing.py

training/                # training_loop.py (the FSDP2 loop), ema.py, checkpointer.py,
                           dataset.py, sampler.py, fsdp_utils.py, logger.py
  rectified_flow/        # the vendored flow-matching core: loss, path, solvers, samplers

data/                    # the training-data pipeline (builds the sharded latent sets)
  src/                   # training_data_builder + optimal_codec_qwen_vae packages
  scripts/               # run_build_sharded_training_set.sh (the builder entrypoint)
  tests/                 # the pipeline's own test suite (run on its own rootdir)

tests/                   # this codebase's test suite (see scripts/run_tests.sh)
  vendor/                # the vendored rectified-flow/DiT unit suite
  generate_integration_fixtures.py   # builds the small REAL training set for the
                                      # end-to-end tests (never committed)

scripts/                 # run_tests.sh (the full-suite orchestrator)

experiments/             # training configs and scripts that submit training/inference PBS jobs
```

## Setup

A pre-provisioned virtualenv with all dependencies is expected. 

```bash
uv sync
```

## Model checkpoints

```
/g/data/dk92/data/BARRADiff/barradiff_rectified_flow_dit
```

## Running training

```bash
bash run_trainer.sh --config /path/to/config.py   # the config carries every run setting
```

The config file is a `build_config() -> TrainerConfig` factory (see
`configs/config.py`; `configs/example_config.py` is a commented
starting point) and is the single source of truth for the experiment:
dataset path, output directory, batch geometry, model sharding, ... -
the launcher itself injects no trainer arguments.  `LOCAL_WORLD_SIZE`
remains the one environment knob, for CPU smoke runs on sessions
without GPUs (default 4 = a 2x2 replicate-x-shard mesh).

Any `trainer.py` flag passed as an argument lands **after** the
`--config` argument and wins, so CLI arguments override the config
file: settings come from defaults < config file < command line.  The
resolved settings are validated by the pydantic `TrainerConfig`.

Multi-node sessions (`PBS_NNODES > 1`) load `openmpi/4.1.4` and use
mpirun as the multi-node process launcher: it starts one torchrun per
node (rank 0's node hosts the c10d rendezvous), each running
`PBS_NGPUS / PBS_NNODES` local ranks.

Resuming is automatic: point the run at an existing output directory
and raise `--total-training-steps`; the latest checkpoint is restored
(weights, optimizer moments, EMA, data-stream position) and training
continues the exact sample stream.  Checkpoints land in
`<run_dir>/dtensor_api/<step>/` (`model_state_dict.pt`,
`ema_state_dict.pt.N`, `optim_state_dict.pt`, `training_states.pt`,
plus `<run_dir>/metrics.jsonl` for the per-step loss log).

Large-model knobs: `--gradient-checkpointing` runs every transformer
block under `torch.utils.checkpoint(use_reentrant=False)`, trading
roughly one extra block forward for a large activation-memory
reduction (a 2.136B run needs it to fit 32 GB V100s: ~27.7 GB peak
with it, out of memory without).  The flag is a plain runtime toggle:
checkpointed and plain runs are bit-identical, and it never changes
the checkpoint format or inference behaviour.  On GPUs without sm80+
(e.g. V100) the attention automatically falls back through the SDPA
priority list to the memory-efficient kernel, so no hardware-specific
configuration is needed.

## Running inference

```bash
export BARRADIFF_DATA_PATH=/path/to/training_set   # its stats/ normalise the latents
bash run_inference.sh --net /path/to/trained_run   # EMA weights by default
```

`--use-model-weights` loads the raw model weights instead.  Solver
knobs: `--steps` (ODE updates), `--solver {euler,heun}`, `--shift`,
`--guidance` (classifier-free strength, >= 1),
`--cfg-drop-channels`.  Predictions are saved as
`<outdir>/<time>/data/<var>_preds-cfg<G>-<weights>.pth` (raw BARRA2
physical units) alongside comparison plots.


