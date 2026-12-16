#PBS-aware environment for the training-data-builder.
#
# Source this before any uv/pytest/build invocation:
#     source scripts/env.sh
#
# Rules encoded here (each with a reason):
# * NEVER use $HOME for caches or temp files (limited disk quota) - the
#   uv cache goes to $PBS_JOBFS when available, /tmp otherwise.
# * UV_LINK_MODE=copy: the project lives on /g/data and the shared venv
#   on /scratch - different filesystems, so hardlinking warns/fails.
# * UV_NO_SYNC=1: this project REUSES the pre-provisioned shared venv
#   (/scratch/z00/jxg900/unitok_tokenizer/.venv, symlinked as .venv).
#   `uv run` would otherwise SYNC (and prune!) that environment against
#   this project's lockfile - destroying the other project's packages.
#   Scripts still pass --no-sync explicitly; this guards bare `uv run`.
# * OMP_NUM_THREADS: PBS sessions export 1, which makes torch
#   convolutions crawl (~10x measured); pin to the PBS core allowance.
#   (The ray workers set their own torch thread count explicitly.)
# * RAY_ENABLE_UV_RUN_RUNTIME_ENV=0: ray's uv-run integration rewrites
#   worker startup to `uv run ... python` which resolves an empty project
#   environment on the worker and kills every worker at `import ray`
#   with the shared symlinked venv.  See build_training_set.py.

# --- caches / temp (NEVER $HOME) ---------------------------------------------
if [ -n "${PBS_JOBFS:-}" ] && [ -d "$PBS_JOBFS" ]; then
    export UV_CACHE_DIR="$PBS_JOBFS/uv-cache"
    mkdir -p "$UV_CACHE_DIR"
else
    export UV_CACHE_DIR="${TMPDIR:-/tmp}/uv-cache"
    mkdir -p "$UV_CACHE_DIR"
fi

# --- uv -----------------------------------------------------------------------
export UV_LINK_MODE=copy
export UV_NO_SYNC=1

# --- compute threads -----------------------------------------------------------
if [ -z "${OMP_NUM_THREADS:-}" ] || [ "${OMP_NUM_THREADS:-}" = "1" ]; then
    export OMP_NUM_THREADS="${PBS_NCPUS:-4}"
fi

# --- ray -----------------------------------------------------------------------
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0

# --- dataset / model locations (defaults; override in the environment) ---------
: "${QWEN_VAE_CKPT_PATH:=/g/data/dk92/data/BARRADiff/barradiff_qwen2.1_vae_with_optimal_codec/qwen2.1_image_vae/diffusion_pytorch_model.safetensors}"
export QWEN_VAE_CKPT_PATH

echo "[env.sh] UV_CACHE_DIR=$UV_CACHE_DIR OMP_NUM_THREADS=$OMP_NUM_THREADS"
