set -eou pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

project=<nci project code>

pbs_log_dir=$script_dir/pbs_logs
mkdir -p $pbs_log_dir

ncpus=12
qsub -P $project -q gpuvolta \
    -l wd -l ncpus=$ncpus -l ngpus=1 -l walltime=10:00:00 -l mem="$(( $ncpus * 7))GB" \
    -l jobfs=100GB -l storage='gdata/dk92+gdata/rt52+gdata/ob53' \
    -o $pbs_log_dir -e $pbs_log_dir \
    -N pbs_barradiff_dit_inference -- \
    /bin/bash -l $script_dir/run_inference_shim.sh

