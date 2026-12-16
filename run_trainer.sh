#!/bin/bash

# Launch the distributed trainer.
#
# Usage:
#   bash run_trainer.sh --config CONFIG.py [trainer.py flags ...]
#
# Every run setting (dataset path, output directory, batch geometry,
# model sharding, ...) comes from the trainer configuration: pass a
# --config CONFIG.py file (a build_config() -> TrainerConfig factory,
# see configs/config.py and configs/example_config.py) and/or plain
# trainer.py flags.  The script itself injects NO trainer arguments -
# the config file is the single source of truth for the experiment.
#
#   LOCAL_WORLD_SIZE        processes per node when no GPUs are available
#                           (CPU smoke runs; default 4 = a 2x2 mesh)
#
# Any trainer.py flag passed as an argument lands AFTER the --config
# argument, and argparse lets the last occurrence win - so CLI
# arguments override the config file (settings come from built-in
# defaults < config file < command line).
#
# Multi-node: when the session spans more than one node the script
# loads openmpi/4.1.4 - mpirun is the multi-node-aware process
# launcher that starts one torchrun per node (rank 0's node hosts the
# rendezvous), which is the layout PBS + a shared filesystem require.
# On a single node without mpirun (e.g. a login-node smoke run) the
# script falls back to a direct torchrun invocation - the wrapper
# targets multi-node and is bypassed only when it cannot run.

set -eu

export PATH=<python virtualenv root directory>/bin:$PATH

# The script's own directory is where trainer.py lives - resolved from
# BASH_SOURCE so the launcher works from any calling directory and in
# any session (PBS_O_WORKDIR points at the ORIGINAL submitting
# directory, which is not necessarily this checkout).
curr_dir="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

hostfile=${PBS_NODEFILE:-''}
created_hostfile=false
if [ -z "$hostfile" ]
then
  hostfile=$(mktemp)
  created_hostfile=true
  echo $(hostname) > $hostfile
fi

num_nodes=${PBS_NNODES:-$(cat $hostfile|sort -u|wc -l)}

# MPI is required in the multi-node setting: mpirun is the
# multi-node-aware process launcher that starts one torchrun on every
# node of the session.
if [ "$num_nodes" -gt 1 ]
then
  if ! command -v module > /dev/null 2>&1
  then
    # a non-login bash may not have inherited the module shell
    # function from the environment - restore it the way a login
    # shell would
    source /etc/profile.d/modules.sh
  fi
  module load openmpi/4.1.4
fi

ngpus=${PBS_NGPUS:-0}
if [ "$ngpus" -gt 0 ]
then
  # PBS_NGPUS counts the GPUs of the WHOLE session, across every node;
  # the per-node (local) world size is the per-node share.  A node
  # never hosts more GPUs than it has, so this division caps the local
  # world size at the node's GPU count: e.g. a 2-node session with
  # PBS_NGPUS=8 runs 8 / 2 = 4 local ranks per node.
  if [ "$ngpus" -lt "$num_nodes" ]
  then
    echo "PBS_NGPUS ($ngpus) is smaller than the node count ($num_nodes) - every node needs at least one local rank" >&2
    exit 1
  fi
  if [ $(( ngpus % num_nodes )) -ne 0 ]
  then
    echo "PBS_NGPUS ($ngpus) is not divisible by the node count ($num_nodes) - cannot size the per-node world" >&2
    exit 1
  fi
  local_world_size=$(( ngpus / num_nodes ))
else
  # CPU smoke run: LOCAL_WORLD_SIZE processes on this node.
  local_world_size=${LOCAL_WORLD_SIZE:-4}
fi

# Single-node gloo (CPU runs) must not try the InfiniBand/edge
# interfaces of a compute node; 'lo' is always right for one node.
# Multi-node CPU runs need a real interface and must set this explicitly.
if [ "$num_nodes" -eq 1 ] && [ -z "${GLOO_SOCKET_IFNAME:-}" ]
then
  export GLOO_SOCKET_IFNAME=lo
fi

function cleanup {
  set +e
  # only a hostfile THIS SCRIPT created is ours to remove ($PBS_NODEFILE
  # belongs to the batch system)
  if [ "$created_hostfile" = true ]; then rm -f $hostfile; fi
  set -e
}
trap "cleanup" EXIT

run_torchrun() {
  torchrun \
    --nnodes=$num_nodes \
    --nproc_per_node=$local_world_size \
    --rdzv_id=0 \
    --rdzv_backend=c10d \
    --rdzv_endpoint="$(head -n1 $hostfile):29601" \
    "$curr_dir"/trainer.py \
    "$@"
}

if command -v mpirun > /dev/null 2>&1
then

  # One launcher script per node: mpirun starts it on every host, each
  # invocation runs one torchrun (node rank via the c10d rendezvous).
  # The script must live on a SHARED filesystem: mktemp's default
  # $TMPDIR is the node-local PBS jobfs, which the other nodes cannot
  # read (bash exits 127 "No such file or directory").  The codebase
  # directory is shared by construction - every node already reads
  # trainer.py from it.  The EXIT traps below remove the file again.
  launcher=$(mktemp "$curr_dir/.run_trainer_launcher.XXXXXX.sh")
  if [ "$created_hostfile" = true ]; then
    trap 'rm -f "$hostfile" "$launcher"' EXIT
  else
    trap 'rm -f "$launcher"' EXIT
  fi
  {
    echo '#!/bin/bash'
    echo "export PATH=$PATH"
    echo "cd '$curr_dir'"
    printf "torchrun --nnodes=$num_nodes --nproc_per_node=$local_world_size"
    printf " --rdzv_id=0 --rdzv_backend=c10d"
    printf " --rdzv_endpoint='%s:29601'" "$(head -n1 $hostfile)"
    printf " '%s/trainer.py'" "$curr_dir"
    # printf %q keeps every argument a single word on the remote side
    printf ' %q' "$@"
    echo
  } > "$launcher"

  mpirun -np $num_nodes \
    --hostfile $hostfile \
    -bind-to none --map-by node \
    -x LD_LIBRARY_PATH -x PATH \
    -x OMP_NUM_THREADS -x PBS_NCPUS \
    -x NCCL_SOCKET_NTHREADS=4 -x NCCL_NSOCKS_PERTHREAD=4 \
    -mca pml ob1 -mca btl ^openib \
    bash "$launcher"

else

  # Single-node fallback (no mpirun in the environment): one local
  # torchrun, identical trainer arguments.
  if [ "$num_nodes" -ne 1 ]
  then
    echo "multi-node runs need mpirun (module load openmpi/4.1.4)" >&2
    exit 1
  fi
  run_torchrun "$@"

fi
