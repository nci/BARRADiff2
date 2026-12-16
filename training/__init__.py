"""Training-side package: the distributed training loop and its support
routines.

Modules:
    training_loop - the FSDP2 training loop (the only entrypoint the
        trainer CLI drives).
    dataset - the sharded latent training set reader.
    sampler - the infinite, resumable dataset sampler.
    ema - the step-based EMA tracker (GPU-resident or CPU-offloaded).
    checkpointer - checkpoint save/load of model / EMA / optimizer /
        training state.
    fsdp_utils - device-mesh construction and the CPU/gloo FSDP
        compatibility shims.
    logger - the shared console logger.
    rectified_flow - the vendored rectified-flow library (probability
        path, training loss, ODE solvers) the loop and the inference
        sampler are built on.
"""

__all__ = ["training_loop", "dataset", "sampler", "ema", "checkpointer",
           "fsdp_utils", "logger", "rectified_flow"]
