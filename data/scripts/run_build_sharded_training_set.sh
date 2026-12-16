#!/usr/bin/env bash
# Entrypoint: build a sharded latent training set for one variable.
#
# Usage:
#   scripts/run_build_sharded_training_set.sh \
#       --var-name <var_name> \
#       --num-samples-per-shard <N> \
#       --output-root <output_root> \
#       [--seed-list "<seed1> <seed2> ..."] \
#       [--start-time <ISO>] [--end-time <ISO>] \
#       [extra builder args...]
#
#   e.g. scripts/run_build_sharded_training_set.sh --var-name tas \
#            --num-samples-per-shard 2000 \
#            --output-root /g/data/pp66/.../barra2_training_data \
#            --start-time 2020-01-01T00:00:00 --end-time 2022-12-31T23:00:00 \
#            --max-workers 12
#   -> /g/data/pp66/.../barra2_training_data/data/tas.0.zarr.zip, tas.100.zarr.zip
#
# One shard per seed in --seed-list (default: "0 100") is built
# sequentially with the same builder, then each zarr store is zipped
# (deflate -1) and verified in parallel, landing in
# <output_root>/data/<var_name>.<seed>.zarr.zip.  After all shards have
# landed, the per-seed running statistics (<tmp>/stats_<seed>/) are
# merged into one pooled state (exact pooled Welford merge:
# training_data_builder.merge_shard_stats) and installed as
# <output_root>/stats/<var_name>_inp.pt / <var_name>_tgt.pt - the
# running statistics of the WHOLE sharded training set.  Missing, torn
# or empty shard stats abort the run: the stats must never silently
# describe less data than data/ contains.
#
# Each seed's builder run starts its OWN local ray cluster (it never
# attaches to a discovery-scan hit - the builder's
# resolve_attach_address) and tears it down, verified, before the
# process exits; the entrypoint additionally waits (bounded, then
# SIGKILL) for any survivor of that teardown before starting the next
# seed, so no seed can ever run on - or overlap with - a half-dead
# cluster of a previous seed (the multi-seed unclean-shutdown crash).
#
# CLI contract (fail loud, argparse-style exit code 2 on usage errors):
#   * --var-name / --num-samples-per-shard / --output-root are REQUIRED.
#   * --seed-list: whitespace-separated shard seeds, default "0 100".
#     Commas are accepted and normalised to spaces. Entries must be
#     non-negative integers (the builder's sampler does
#     np.random.default_rng(seed), whose error for e.g. -1 is a deep,
#     confusing stack trace) and must not repeat (two shards with the
#     same seed would race their background zip/move steps onto the
#     same <var>.<seed>.zarr.zip path and silently lose one shard).
#   * --start-time / --end-time default to the builder's own sampler
#     window defaults and are ALWAYS forwarded explicitly (one code
#     path, so the forwarding is exercised on every invocation). The
#     builder parses them with datetime.fromisoformat at driver start,
#     i.e. a malformed value fails within seconds, before any compute.
#   * Any other argument is forwarded VERBATIM to the builder (e.g.
#     --max-workers 12, --patch-size 128) - EXCEPT the builder options
#     that the wrapper manages under a DIFFERENT flag and therefore
#     cannot be overridden (--var, --total-samples, --seed): argparse
#     lets the LAST occurrence of a repeated option win, so a stray
#     builder-style --seed would silently override the shard-seed loop
#     and make every shard identical. Those are rejected with a usage
#     error instead. (--output-root/--start-time/--end-time share their
#     names with wrapper options, so every occurrence is consumed by
#     the wrapper's own parser and simply sets the wrapper's value.)
#   * Option values may be passed as "--opt value" or "--opt=value";
#     a value that is empty or starts with '-' is rejected (argparse
#     semantics: it would otherwise silently swallow the next flag).
#
# All `uv run` invocations pass --directory "$repo_root": `uv run`
# resolves the project (and its .venv) from the CURRENT directory, and
# this entrypoint must work from any cwd (measured failure mode: run
# from elsewhere -> "outside of a project" -> uv picks an unrelated
# managed python without the training_data_builder package).
#
# Stale-ray guard: every builder run starts (or attaches to) a ray
# cluster whose processes carry THIS job's ray temp dir
# ($TMPDIR/ray/session_...) in their command line.  The builder owns
# its cluster and tears it down with ray.shutdown(wait_for_processes=True),
# but a process stuck in an uninterruptible syscall (e.g. the GCS's
# RocksDB fsync on slow storage) can outlive even SIGKILL for a while.
# Such a survivor is dangerous for the NEXT seed: the two clusters would
# overlap (12 VAE workers + torch memory twice, past the PBS cgroup
# limit), and anything that still uses ray's legacy machine-wide
# discovery (RAY_ADDRESS=auto) would reattach to the half-dead cluster
# and die with it.  _wait_for_ray_teardown therefore makes the seed
# loop wait for a just-finished seed's ray processes to be gone before
# the next seed starts (bounded, then SIGKILL of the survivors - which
# are provably this seed's own, see below).
#
# The script is structured as functions + a main guard
# (`[[ "${BASH_SOURCE[0]}" == "$0" ]]`) so tests can source it and unit
# test parse_args without triggering a build.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"

# shellcheck source=env.sh
source "$script_dir/env.sh"

# Ray's temp dir for this job (ray's own default: $TMPDIR/ray; $TMPDIR
# is per-PBS-job, so the match below can only ever hit THIS job's
# clusters - never another user's ray on a shared machine).
RAY_TEMP_DIR="${TMPDIR:-/tmp}/ray"
# How long the guard waits for a seed's cluster to exit on its own
# before SIGKILLing the survivors (env-overridable for tests).
: "${RAY_TEARDOWN_TIMEOUT:=60}"

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

# Defaults for the optional inputs.  The time defaults MUST stay equal
# to the sampler-window defaults of
# training_data_builder.build_training_set.main() - they are always
# forwarded explicitly, and a silent drift would change which times get
# sampled for every caller that omits --start-time/--end-time (pinned
# by tests/test_run_build_sharded_training_set.py).
DEFAULT_SEED_LIST="0 100"
DEFAULT_START_TIME="2000-01-01T00:00:00"
DEFAULT_END_TIME="2022-12-31T23:00:00"

# Parsed option values (globals set by parse_args, consumed by main).
var_name=""
num_samples_per_shard=""
output_root=""
seed_list="$DEFAULT_SEED_LIST"
start_time="$DEFAULT_START_TIME"
end_time="$DEFAULT_END_TIME"
extra_args=()

usage() {
    cat <<'EOF'
Usage: scripts/run_build_sharded_training_set.sh --var-name VAR
           --num-samples-per-shard N --output-root DIR
           [--seed-list "S1 S2 ..."] [--start-time ISO] [--end-time ISO]
           [extra builder args ...]

Required:
  --var-name               BARRA2 variable name; must be mapped to ERA5
                           (list them: scripts/print_all_barra2_variables.py)
  --num-samples-per-shard  samples per shard (positive integer)
  --output-root            output directory (created if absent; shards
                            land in <output_root>/data/<var>.<seed>.zarr.zip,
                            merged running stats in
                            <output_root>/stats/<var>_inp.pt / <var>_tgt.pt)

Optional:
  --seed-list    whitespace- (or comma-) separated shard seeds,
                 non-negative integers without duplicates
                 (default: "0 100")
  --start-time   sampler window start, ISO 8601
                 (default: 2000-01-01T00:00:00)
  --end-time     sampler window end, ISO 8601
                 (default: 2022-12-31T23:00:00)

Any other argument is forwarded to
training_data_builder.build_training_set (e.g. --max-workers 12,
--patch-size 128), except --var / --total-samples / --seed, which this
wrapper manages as --var-name / --num-samples-per-shard / --seed-list.
EOF
}

die() {
    echo "run_build_sharded_training_set.sh: error: $*" >&2
    usage >&2
    exit 2
}

# _need_value FLAG VALUE: argparse-style guard for an option's value.
_need_value() {
    if [ -z "${2-}" ]; then
        die "option $1 requires a non-empty value"
    fi
    case $2 in
        -*) die "option $1 requires a value, got '$2' (values starting \
with '-' would swallow the next flag)" ;;
    esac
}

# ---------------------------------------------------------------------------
# Stale-ray teardown guard (see the header note)
# ---------------------------------------------------------------------------

# Pids of this job's ray processes: same UID as us AND a command line
# under $RAY_TEMP_DIR/ (every ray subprocess carries its session dir
# there: --log_dir / --session-dir / --raylet_socket_name /
# --stdout-filepath ...).  Empty output (and exit 0) when there are
# none: pgrep exits 1 on no match, which would trip set -e.
_ray_pids_of_this_job() {
    pgrep -u "$(id -u)" -f "$RAY_TEMP_DIR/" 2>/dev/null | sort -n || true
}

# _wait_for_ray_teardown LABEL TIMEOUT_BEFORE_FILE
#   LABEL         which seed's teardown this is (messages)
#   TIMEOUT       seconds to wait for the stragglers to exit on their
#                 own before SIGKILLing them
#   BEFORE_FILE   a file with the pids (one per line, sorted) that were
#                 alive BEFORE the seed ran
#
# Waits until no ray pid born DURING the seed is alive any more, then
# SIGKILLs any that survived the timeout, and aborts the run if even
# SIGKILL cannot reap them (a D-state process: proceeding would start
# the next seed on top of a half-dead cluster - exactly the failure
# this guard exists to prevent).
#
# Only pids NOT in BEFORE_FILE are ever killed: a cluster that predates
# this script invocation (a dev machine's `ray start`, a previous run
# of the script in a shared $TMPDIR) is left completely alone - the
# builder no longer attaches to discovery-scan hits anyway, so such a
# pre-existing cluster can only slow the run, never break it.
_wait_for_ray_teardown() {
    local label=$1 timeout=$2 before_file=$3
    local deadline=$((SECONDS + timeout)) stragglers
    while :; do
        stragglers="$(comm -13 <(sort -n "$before_file") \
                          <(_ray_pids_of_this_job))"
        [ -z "$stragglers" ] && return 0
        if [ "$SECONDS" -ge "$deadline" ]; then
            echo "run_build_sharded_training_set.sh: WARNING: ray \
cluster processes from $label still alive after ${timeout}s: \
$(echo $stragglers | tr '\n' ' ') - SIGKILLing them" >&2
            # shellcheck disable=SC2086  # stragglers are numeric pids
            kill -9 $stragglers 2>/dev/null || true
            sleep 2
            stragglers="$(comm -13 <(sort -n "$before_file") \
                              <(_ray_pids_of_this_job))"
            if [ -n "$stragglers" ]; then
                die "could not terminate stale ray processes from \
$label: $(echo $stragglers | tr '\n' ' ') (a process in an \
uninterruptible syscall cannot even take SIGKILL; the next seed must \
not start while it lives - check storage health and re-run)"
            fi
            echo "run_build_sharded_training_set.sh: stale ray \
processes from $label killed" >&2
            return 0
        fi
        sleep 1
    done
}

parse_args() {
    # Normalise "--opt=value" into "--opt value" so every option has a
    # single code path (and an empty "--opt=" becomes a caught missing
    # value instead of a silently-accepted empty string). This also
    # normalises forwarded builder options, which is argparse-equivalent.
    local argv=() a
    for a in "$@"; do
        case $a in
            --*=*) argv+=("${a%%=*}" "${a#*=}") ;;
            *)     argv+=("$a") ;;
        esac
    done
    set -- "${argv[@]}"

    while [ "$#" -gt 0 ]; do
        case $1 in
            --var-name)
                _need_value "$1" "${2-}"
                var_name=$2
                shift 2
                ;;
            --num-samples-per-shard)
                _need_value "$1" "${2-}"
                num_samples_per_shard=$2
                shift 2
                ;;
            --output-root)
                _need_value "$1" "${2-}"
                output_root=$2
                shift 2
                ;;
            --seed-list)
                _need_value "$1" "${2-}"
                seed_list=$2
                shift 2
                ;;
            --start-time)
                _need_value "$1" "${2-}"
                start_time=$2
                shift 2
                ;;
            --end-time)
                _need_value "$1" "${2-}"
                end_time=$2
                shift 2
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                extra_args+=("$1")
                shift
                ;;
        esac
    done

    # --- required options -----------------------------------------------
    local missing=""
    [ -n "$var_name" ]              || missing="$missing --var-name"
    [ -n "$num_samples_per_shard" ] || missing="$missing --num-samples-per-shard"
    [ -n "$output_root" ]           || missing="$missing --output-root"
    if [ -n "$missing" ]; then
        die "missing required option(s):$missing"
    fi

    # --- value validation (fail BEFORE hours of builder compute) --------
    # BARRA2 variable names are [A-Za-z0-9_]+ (tas, ta850, sfcWind, ...);
    # anything else would corrupt the shard path/filename
    # <output_root>/data/<var_name>.<seed>.zarr.zip.
    case $var_name in
        *[!A-Za-z0-9_]*)
            die "--var-name must be a BARRA2 variable name ([A-Za-z0-9_]+), \
got '$var_name'"
            ;;
    esac

    # positive integer; leading zeros are decimal, not octal (10#)
    case $num_samples_per_shard in
        *[!0-9]*)
            die "--num-samples-per-shard must be a positive integer, got \
'$num_samples_per_shard'"
            ;;
    esac
    num_samples_per_shard=$((10#$num_samples_per_shard))
    [ "$num_samples_per_shard" -gt 0 ] \
        || die "--num-samples-per-shard must be positive, got 0"

    # seed list: normalise separators, validate entries, reject duplicates
    local seeds=() tok seen=""
    seed_list="${seed_list//,/ }"
    for tok in $seed_list; do
        case $tok in
            *[!0-9]*)
                die "--seed-list entries must be non-negative integers, \
got '$tok'"
                ;;
        esac
        seeds+=("$((10#$tok))")
    done
    if [ "${#seeds[@]}" -eq 0 ]; then
        die "--seed-list must name at least one shard seed (got an \
empty list)"
    fi
    for tok in "${seeds[@]}"; do
        case " $seen " in
            *" $tok "*)
                die "--seed-list contains duplicate seed $tok: two shards \
with the same seed would race their background zip/move steps onto the \
same output file and silently lose one shard"
                ;;
        esac
        seen="$seen $tok"
    done
    seed_list="${seeds[*]}"

    # times: non-empty (the builder's fromisoformat is the authority and
    # fails at driver start, before any compute)
    [ -n "$start_time" ] || die "--start-time must be a non-empty ISO 8601 \
timestamp"
    [ -n "$end_time" ]   || die "--end-time must be a non-empty ISO 8601 \
timestamp"

    # --- builder options this wrapper owns must not be forwarded --------
    # --var / --total-samples / --seed are the builder flags the wrapper
    # manages as --var-name / --num-samples-per-shard / --seed-list; a
    # forwarded copy would come AFTER the wrapper's own value in the
    # builder's argv and win (argparse: last occurrence wins).
    local extra
    for extra in "${extra_args[@]}"; do
        case $extra in
            --var|--total-samples|--seed)
                die "$extra is managed by this wrapper (as --var-name / \
--num-samples-per-shard / --seed-list); a forwarded copy would override \
the wrapper's value (argparse: last occurrence wins)"
                ;;
        esac
    done
}

# ---------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------

main() {
    parse_args "$@"

    # normalise to an absolute path: the builder may be invoked from anywhere
    mkdir -p "$output_root"
    output_root="$(cd "$output_root" && pwd -P)"

    tmp_output_root=${output_root}_${var_name}

    rm -rf "$tmp_output_root"
    mkdir -p "$output_root/data"

    # Pids of the per-shard zip+verify subshells.  A bare `wait` returns
    # 0 even when background jobs fail (measured on bash 4.4), which
    # would silently swallow a failed zip/verify/move and still print
    # "done" - waiting per-pid propagates the failure (set -e aborts).
    local zip_pids=() pid seed

    # shellcheck disable=SC2086  # word splitting is the point: seed_list
    # is a validated, whitespace-separated list of seeds.
    for seed in $seed_list
    do
        # Ray pids alive BEFORE this seed (the teardown guard's diff
        # baseline: only pids born during the seed are ever touched).
        local seed_pids_before
        seed_pids_before="$(mktemp "${TMPDIR:-/tmp}/tdb_ray_pids.XXXXXX")"
        _ray_pids_of_this_job > "$seed_pids_before"

        # Build one shard.  --no-sync is redundant with env.sh's UV_NO_SYNC=1
        # but keeps the command safe when env.sh was not sourced.
        uv run --no-sync --directory "$repo_root" \
            python -m training_data_builder.build_training_set \
            --output-root "$tmp_output_root" \
            --total-samples "$num_samples_per_shard" \
            --seed "$seed" \
            --var "$var_name" \
            --start-time "$start_time" \
            --end-time "$end_time" \
            "${extra_args[@]}"

        # The builder tore its own cluster down (verified in-process);
        # belt and braces: make sure nothing of THIS seed's ray cluster
        # survives until the next seed starts (see the header note).
        _wait_for_ray_teardown "seed $seed" "$RAY_TEARDOWN_TIMEOUT" \
            "$seed_pids_before"
        rm -f "$seed_pids_before"

        rm -rf "$tmp_output_root/data_${seed}" "$tmp_output_root/stats_${seed}"
        mv "$tmp_output_root/data" "$tmp_output_root/data_${seed}"
        # Task checkpoints are seed-specific (the sampler sequence and
        # therefore the sample set differ per seed) and must not leak
        # into the next shard's resume logic - the next shard's
        # checkpoint would otherwise claim the previous shard's sample
        # indices and silently skip samples it never built.
        rm -rf "$tmp_output_root/tasks"
        # Running stats are seed-specific too (each describes only its
        # own shard's samples); park them per seed so the merge below
        # can pool ALL shards into the training set's final stats.
        mv "$tmp_output_root/stats" "$tmp_output_root/stats_${seed}"

        (
            set -eu
            store_dir="$tmp_output_root/data_${seed}/$var_name"
            zarr_zip_file=$var_name.$seed.zarr.zip
            zip_path="$store_dir/$zarr_zip_file"

            rm -f "$zip_path"
            # '.' and not '*': bash globs skip dotfiles, and a zarr store
            # keeps its metadata in .zgroup / .zarray / .zattrs (the original
            # template's `zip ... *` produced stores no zarr can reopen).
            (cd "$store_dir" && zip -q -r -1 "$zip_path" .)

            uv run --no-sync --directory "$repo_root" python -c "
import zarr
from zarr.storage import ZipStore
ds = zarr.open_group(ZipStore('$zip_path', mode='r'), mode='r')
assert ds['input'].shape[0] > 0, 'empty input shard'
assert ds['target'].shape[0] > 0, 'empty target shard'
print('verified $zarr_zip_file:', ds['input'].shape, ds['target'].shape)
"

            rm -f "$output_root/data/$zarr_zip_file"
            mv "$zip_path" "$output_root/data/$zarr_zip_file"
            rm -rf "$tmp_output_root/data_${seed}"
        ) &
        zip_pids+=($!)

    done

    for pid in "${zip_pids[@]}"; do
        wait "$pid"
    done

    # 1) merge the running stats across all shards
    #    (<tmp_output_root>/stats_<seed>, one per seed, each describing
    #    exactly its own shard's rows) into one pooled state, and
    # 2) replace the running stats files in <output_root>/stats/ by the
    #    merged state (stale files from a previous run included).  The
    #    merge is exact (pooled Welford) and fail-loud: a missing/torn/
    #    empty shard stats file aborts the entrypoint here instead of
    #    installing stats that silently describe less data than the
    #    shards in <output_root>/data/.
    local shard_stats_dirs=()
    # shellcheck disable=SC2086  # word splitting is the point: seed_list
    # is a validated, whitespace-separated list of seeds.
    for seed in $seed_list
    do
        shard_stats_dirs+=("$tmp_output_root/stats_${seed}")
    done
    uv run --no-sync --directory "$repo_root" \
        python -m training_data_builder.merge_shard_stats \
        --var-name "$var_name" \
        --shard-stats-dirs "${shard_stats_dirs[@]}" \
        --output-dir "$output_root/stats"

    rm -rf "$tmp_output_root"
    echo "done: shards for '$var_name' in $output_root/data/ (merged running stats in $output_root/stats/)"
}

# Main guard: run when executed, skip when sourced (tests unit-test
# parse_args by sourcing this file).
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    main "$@"
fi
