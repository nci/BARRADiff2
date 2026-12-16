set -eou pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

project=<nci project code>

pbs_log_dir=$script_dir/pbs_logs
mkdir -p $pbs_log_dir

ncpus=96
qsub -P $project -q gpuvolta \
    -l wd -l ncpus=$ncpus -l ngpus=8 -l walltime=48:00:00 -l mem="$(( $ncpus * 7))GB" \
    -l jobfs=100GB -l storage='gdata/dk92+gdata/rt52+gdata/ob53' \
    -o $pbs_log_dir -e $pbs_log_dir \
    -N pbs_barradiff_dit -- \
    /bin/bash -l $script_dir/../run_trainer.sh \
        --config $script_dir/config_8xV100_gpus.py

