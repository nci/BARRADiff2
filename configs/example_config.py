"""An example trainer config file.

Run it directly to sanity-check a configuration::

    python configs/example_config.py

or point the trainer at it (CLI options still override these settings)::

    bash run_trainer.sh --config configs/example_config.py
"""

from configs.config import TrainerConfig


def build_config() -> TrainerConfig:
    """The factory the config loader invokes (must export this name)."""
    return TrainerConfig(
        # ---- data: the sharded latent training set ----------------------
        dataset_path="/g/data/pp66/EXAMPLE/barra2_training_data",
        batch_gpu=8,
        grad_accumulation=2,

        # ---- run ---------------------------------------------------------
        run_dir="/g/data/pp66/EXAMPLE/runs/00000-dit-flow",
        seed=0,
        model_shards=2,          # 8 GPUs -> 4 replicas x 2 shards

        # ---- DiT ----------------------------------------------------------
        model_hidden=512,
        model_heads=16,          # head width 32 -> RoPE axes (8, 8, 8, 8)
        model_depth=6,
        model_depth_single=12,
        model_mlp_ratio=3.0,
        model_patch_size=2,      # 16x16 latents -> 8x8 token grid
        model_time_embed_dim=256,

        # ---- rectified-flow loss ------------------------------------------
        loss_time_sampler="logit_normal",
        loss_time_mean=0.0,
        loss_time_std=1.0,

        # ---- optimizer + warmup-stable-decay schedule ---------------------
        base_lr=1e-4,
        optimizer_betas=(0.9, 0.99),
        lr_warmup_steps=1_000,
        lr_decay_steps=None,     # None = decay over the final 10% of the run

        # ---- EMA -----------------------------------------------------------
        ema_halflife_steps=500,
        ema_rampup_ratio=0.09,
        ema_update_every_n_steps=1,
        ema_cpu_offload=False,   # True keeps the EMA in host memory

        # ---- length and cadence --------------------------------------------
        total_training_steps=200_000,
        status_every_n_steps=100,
        checkpoint_every_n_steps=2_000,

        # ---- numerics --------------------------------------------------------
        mixed_precision_dtype="bfloat16",
        force_finite=False,
        cudnn_benchmark=False,
    )


if __name__ == "__main__":
    cfg = build_config()
    cfg.validate_schedule()
    print(cfg.model_dump_json(indent=2))
