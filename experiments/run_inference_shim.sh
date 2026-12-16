set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export BARRADIFF_EXPERIMENT=00000-dit-flow
export BARRADIFF_OUTPUT_ROOT=/g/data/dk92/data/BARRADiff/barradiff_rectified_flow_dit/model_weights
export BARRADIFF_DATA_PATH=/g/data/dk92/data/BARRADiff/barradiff_rectified_flow_dit/training_set
export BARRADIFF_INFERENCE_ROOT=/scratch/barradiff_dit_outputs

export INFERENCE_STEPS=32

export BARRADIFF_VAR_TIME='2017-03-01T01:00:00'

var_list_file=(mktemp)

#cat > $var_list_file <<-EOF
#tas uas vas ps psl prw pr clt rldscs rlds CAPE
#ta200 ua200 va200 wap200 zg200 hus200
#ta500 ua500 va500 wap500 zg500 hus500
#ta700 ua700 va700 wap700 zg700 hus700
#ta850 ua850 va850 wap850 zg850 hus850
#EOF

cat > $var_list_file <<-EOF
tas uas vas pr clt
EOF

export BARRADIFF_VAR_NAMES=$(cat $var_list_file)
rm -f $var_list_file

/bin/bash $script_dir/../run_inference.sh

