#!/bin/bash

# Generate downscaled BARRA-C2 fields with a trained flow-matching DiT.
#
# Usage:
#   bash run_inference.sh [--net RUN_DIR] [inference.py flags ...]
#
# Environment variables (working production defaults, overridable):
#   BARRADIFF_OUTPUT_ROOT   training output root; the default --net is
#                           $BARRADIFF_OUTPUT_ROOT/$BARRADIFF_EXPERIMENT
#   BARRADIFF_EXPERIMENT    training run subdirectory (00000-dit-flow)
#   BARRADIFF_DATA_PATH     training set root (its stats/ normalises
#                           the latents; REQUIRED to set)
#   BARRADIFF_INFERENCE_ROOT  output root for the predictions
#   INFERENCE_STEPS         ODE solver updates (default 2 - deliberately
#                           small so CPU smoke runs are fast; a
#                          full-quality run is a matter of exporting
#                           INFERENCE_STEPS=32)
#
# Any inference.py flag passed as an argument lands AFTER the defaults
# and wins (argparse: last occurrence wins), e.g.
#   bash run_inference.sh --steps 8 --guidance 2.5

set -eu

export PATH=<python virutalenv root directory>/bin:$PATH

# The vendored training-data-builder packages (training_data_builder +
# optimal_codec_qwen_vae - the continuous VAE + optimal codec of the
# inference path) are importable from this venv via its site-packages
# path file (data/src on sys.path); inference.py also adds its own
# checkout's data/src first.
export QWEN_VAE_CKPT_PATH=${QWEN_VAE_CKPT_PATH:-/g/data/dk92/data/BARRADiff/barradiff_qwen2.1_vae_with_optimal_codec/qwen2.1_image_vae/diffusion_pytorch_model.safetensors}

experiment=${BARRADIFF_EXPERIMENT:-00000-dit-flow}
training_run_root=${BARRADIFF_OUTPUT_ROOT:-<training output root>}/$experiment
stats_root=${BARRADIFF_DATA_PATH:-<training data root>}/stats
output_root=${BARRADIFF_INFERENCE_ROOT:-<inference output root>}/$experiment

if [ ! -d "$stats_root" ]
then
  echo "$stats_root is not accessible (set BARRADIFF_DATA_PATH to the training set root)" >&2
  exit 1
fi

# Number of ODE solver updates. The default is deliberately small: the
# focus of this script on CPU-only sessions is implementation
# correctness, not sampling quality.
inference_steps=${INFERENCE_STEPS:-32}

var_time=${BARRADIFF_VAR_TIME:-2022-01-01T01:00:00}

barra2_var_names=${BARRADIFF_VAR_NAMES:-tas}

curr_dir="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

for var_name in $barra2_var_names
do
    python "$curr_dir"/inference.py \
        --net="$training_run_root" \
        --var-name="$var_name" \
        --var-time="$var_time" \
        --guidance=2.5 \
        --steps="$inference_steps" \
        --stats-root="$stats_root" \
        --outdir="$output_root" \
        "$@"
done
