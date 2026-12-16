"""Tests for scripts/run_build_sharded_training_set.sh (the entrypoint).

The entrypoint is a bash wrapper around
``training_data_builder.build_training_set`` that loops over shard
seeds, then zips + verifies each finished zarr store.  Because it is
bash, regressions do not surface as Python exceptions - they surface
as *silently* wrong or missing training data, which is exactly what
these tests guard against.

Defect risks mitigated here:

* **Seed-loop regressions**: the shard loop must iterate the
  user-supplied ``--seed-list`` (default ``"0 100"``) - a hardcoded or
  mis-expanded list silently produces duplicate/missing shards, and a
  training set built from duplicated seeds looks perfectly valid while
  halving the effective data.
* **Silent shard loss via bare ``wait``**: a bare ``wait`` returns 0
  even when the background zip/verify/move subshells fail (measured on
  bash 4.4), so the entrypoint used to print ``done`` and exit 0 after
  losing a shard.  The per-pid wait must propagate any failure.
* **Silently under-describing running stats**: after all shards land,
  the per-seed stats must be merged into ONE pooled state installed in
  ``<out>/stats/`` - a dropped shard, a merge that never ran (failed
  wait), a stale unreplaced stats file, or a merge wired to the wrong
  dirs would leave statistics that do not describe the shipped data,
  with nothing else in the pipeline noticing.
* **Stray builder options overriding the wrapper**: argparse lets the
  *last* occurrence of a repeated option win, so a forwarded
  ``--seed``/``--var``/``--total-samples`` would silently override the
  wrapper's shard loop (all shards identical) or sample count.
* **Deep, late failures from bad inputs**: an invalid seed/negative
  seed/zero sample count only fails deep inside the builder (after ray
  boot, sometimes after compute), with a confusing stack trace; the
  wrapper must reject them in <1 s with a message naming the option.
* **Option-value swallowing**: ``--var-name`` at the end of a command
  line must not silently consume the next flag (argparse semantics:
  values starting with ``-`` are rejected).
* **cwd-dependence**: the entrypoint must behave identically from any
  cwd (the ``--directory "$repo_root"`` mitigation), and must keep
  quoting every path (output roots with spaces).
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest
import numpy as np
import torch
import zarr
from zarr.storage import ZipStore

from helpers import pooled_channel_moments

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
SCRIPT = SCRIPTS_DIR / "run_build_sharded_training_set.sh"

# The wrapper's optional-input defaults.  --start-time/--end-time are
# pinned against the builder's own argparse defaults by
# TestCliContractPinnedToBuilder below; the seed default is wrapper-only.
DEFAULT_SEED_LIST = "0 100"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bash_parse(argv):
    """Run the entrypoint's ``parse_args`` by sourcing the script.

    The script is main-guarded (``[[ "${BASH_SOURCE[0]}" == "$0" ]]``),
    so sourcing it defines the parsing functions without starting a
    build.  ``bash -c CODE NAME ARGS...`` puts ARGS into the sourced
    script's ``"$@"``.

    Returns ``(CompletedProcess, parsed-or-None)`` where ``parsed`` is a
    dict of the option globals (plus the forwarded ``extra_args`` list),
    or ``None`` when parse_args exited non-zero.
    """
    code = "\n".join([
        f"source {shlex.quote(str(SCRIPT))}",
        'parse_args "$@"',
        'printf \'var_name=%s\\n\' "$var_name"',
        'printf \'num_samples_per_shard=%s\\n\' "$num_samples_per_shard"',
        'printf \'output_root=%s\\n\' "$output_root"',
        'printf \'seed_list=%s\\n\' "$seed_list"',
        'printf \'start_time=%s\\n\' "$start_time"',
        'printf \'end_time=%s\\n\' "$end_time"',
        'if [ ${#extra_args[@]} -gt 0 ]; then '
        'printf \'extra_args=%s\\n\' "${extra_args[@]}"; fi',
    ])
    proc = subprocess.run(["bash", "-c", code, "parse_args", *argv],
                          capture_output=True, text=True, timeout=120)
    parsed = None
    if proc.returncode == 0:
        parsed = {"extra_args": []}
        for line in proc.stdout.splitlines():
            if line.startswith("[env.sh]"):
                continue  # env.sh's informational banner
            key, _, value = line.partition("=")
            if key == "extra_args":
                parsed["extra_args"].append(value)
            else:
                parsed[key] = value
    return proc, parsed


def _expect_usage_error(argv, *message_fragments):
    """Assert argv is rejected with argparse-style exit code 2 and a
    message naming the problem (failures must be loud AND diagnosable)."""
    proc, parsed = _bash_parse(argv)
    assert proc.returncode == 2, (proc.stdout, proc.stderr)
    assert parsed is None
    for fragment in message_fragments:
        assert fragment in proc.stderr, proc.stderr


# A drop-in `uv` stub.  It emulates exactly the three invocation shapes
# the entrypoint makes ...
#   uv run --no-sync --directory REPO python -m training_data_builder.build_training_set ...
#   uv run --no-sync --directory REPO python -m training_data_builder.merge_shard_stats ...
#   uv run --no-sync --directory REPO python -c <zip verification probe>
# ... logging every invocation as one JSON line, creating a REAL tiny
# zarr store + the builder's REAL stats side files for builder
# invocations (so the script's zip + verify + merge steps exercise real
# zarr and real merge code paths), and exec'ing the verification probe
# and the stats-merge CLI verbatim with the test run's own interpreter
# (only `uv` is stubbed - the merge wiring must run the real merger).
FAKE_UV = """#!__PYTHON__
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]

with open(os.environ["FAKE_UV_LOG"], "a") as fh:
    fh.write(json.dumps(args) + "\\n")


def value_of(flag):
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(flag + "="):
            return a[len(flag) + 1:]
    return None


if "-m" in args:
    module = args[args.index("-m") + 1]

    # The stats-merge step runs the REAL CLI (only uv is stubbed): the
    # merged state dicts the entrypoint installs must come from the
    # real merge code, not from an emulation that could share its bugs.
    if module == "training_data_builder.merge_shard_stats":
        os.execv(sys.executable,
                 [sys.executable, "-m", *args[args.index("-m") + 1:]])

    if os.environ.get("FAKE_UV_FAIL_BUILDS") == "1":
        print("fake uv: simulated builder failure", file=sys.stderr)
        sys.exit(1)
    import numpy as np
    import torch
    import zarr
    out_root = Path(value_of("--output-root"))
    var = value_of("--var")
    seed = int(value_of("--seed"))
    n = int(value_of("--total-samples"))
    group = zarr.open_group(str(out_root / "data" / var), mode="w")
    # tag the store content with the shard seed so tests can prove
    # which seed built which shard
    inp = np.full((n, 8, 4, 4), seed, dtype="f4")
    tgt = np.full((n, 8, 4, 4), -seed, dtype="f4")
    group.create_dataset("input", data=inp)
    group.create_dataset("target", data=tgt)
    # mirror the real builder's running-stats side files: the pooled
    # per-channel moments of EXACTLY the stored latents (computed with
    # numpy, independent of the code under test, so the merge oracle
    # cannot be self-fulfilling), in the layout the entrypoint's merge
    # step consumes (<out>/stats/<var>_inp.pt / <var>_tgt.pt).
    stats_dir = out_root / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    for suffix, arr in (("inp", inp), ("tgt", tgt)):
        a = arr.astype(np.float64)
        if os.environ.get("FAKE_UV_ZERO_BATCH_STATS") == "1":
            # a loadable-but-empty state dict (a torn file in disguise):
            # the strict merger must refuse it
            sd = {"running_mean": torch.zeros(a.shape[1],
                                              dtype=torch.float64),
                  "running_var": torch.zeros(a.shape[1],
                                             dtype=torch.float64),
                  "num_batches_tracked": torch.tensor(0,
                                                      dtype=torch.int64),
                  "num_values_tracked": torch.tensor(0,
                                                     dtype=torch.int64)}
        else:
            sd = {"running_mean": torch.as_tensor(a.mean(axis=(0, 2, 3))),
                  "running_var": torch.as_tensor(
                      a.var(axis=(0, 2, 3), ddof=1)),
                  "num_batches_tracked": torch.tensor(
                      arr.shape[0], dtype=torch.int64),
                  "num_values_tracked": torch.tensor(
                      arr.shape[0] * arr.shape[2] * arr.shape[3],
                      dtype=torch.int64)}
        torch.save(sd, stats_dir / (var + "_" + suffix + ".pt"))
    sys.exit(0)

if "-c" in args:
    if os.environ.get("FAKE_UV_FAIL_VERIFY") == "1":
        print("fake uv: simulated verification failure", file=sys.stderr)
        sys.exit(1)
    code = args[args.index("-c") + 1]
    os.execv(sys.executable, [sys.executable, "-c", code])

print("fake uv: unexpected invocation: %r" % (args,), file=sys.stderr)
sys.exit(3)
"""


def _make_fake_uv(tmp_path):
    """Install the uv stub on a private PATH dir; returns (bin_dir, log)."""
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir(exist_ok=True)
    fake = bin_dir / "uv"
    fake.write_text(FAKE_UV.replace("__PYTHON__", sys.executable))
    fake.chmod(0o755)
    return bin_dir, tmp_path / "uv.log"


def _run_entrypoint(argv, *, bin_dir, log, cwd, env_extra=None, timeout=300):
    """Execute the real entrypoint with the uv stub on PATH.

    Runs from ``cwd`` (deliberately not the repo) so cwd-independence is
    exercised on every end-to-end test (the --directory mitigation).
    """
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    env["FAKE_UV_LOG"] = str(log)
    env.update(env_extra or {})
    return subprocess.run(["bash", str(SCRIPT), *argv], cwd=cwd,
                          capture_output=True, text=True, env=env,
                          timeout=timeout)


def _requires_shell_tools():
    if shutil.which("bash") is None:
        pytest.skip("bash not available - the entrypoint is a bash script")
    if shutil.which("zip") is None:
        pytest.skip("zip not available - the entrypoint shards with zip")


def _read_invocations(log):
    return [json.loads(line) for line in log.read_text().splitlines()]


def _builder_invocations(invocations):
    """The shard-build ``python -m`` invocations.  The entrypoint's
    ``-m`` channel now carries TWO modules (the builder and the
    stats-merge CLI), so counting bare ``-m`` occurrences would count
    merges as builds - the builder module must be named explicitly."""
    return [a for a in invocations
            if "training_data_builder.build_training_set" in a]


def _merge_invocations(invocations):
    return [a for a in invocations
            if "training_data_builder.merge_shard_stats" in a]


def _assert_merged_stats_match_oracle(out_dir, var, zip_paths,
                                      num_samples_per_shard,
                                      rtol=1e-12, atol=1e-12):
    """THE merged-stats contract of the entrypoint: the two state dicts
    in <out_dir>/stats/ equal the pooled per-channel numpy mean /
    unbiased variance over the rows of EVERY landed shard, with one
    tracked sample per stored row."""
    inputs, targets = [], []
    for zp in zip_paths:
        ds = zarr.open_group(ZipStore(str(zp), mode="r"), mode="r")
        inputs.append(np.asarray(ds["input"][:]))
        targets.append(np.asarray(ds["target"][:]))
    stats_dir = Path(out_dir) / "stats"
    for suffix, arrays in (("inp", inputs), ("tgt", targets)):
        union = np.concatenate(arrays, axis=0)
        oracle_mean, oracle_var = pooled_channel_moments(union)
        sd = torch.load(stats_dir / f"{var}_{suffix}.pt", weights_only=True)
        np.testing.assert_allclose(sd["running_mean"].numpy(), oracle_mean,
                                   rtol=rtol, atol=atol)
        np.testing.assert_allclose(sd["running_var"].numpy(), oracle_var,
                                   rtol=rtol, atol=atol)
        assert int(sd["num_batches_tracked"]) == union.shape[0]
        assert int(sd["num_batches_tracked"]) == \
            num_samples_per_shard * len(zip_paths)
        assert int(sd["num_values_tracked"]) == \
            union.shape[0] * union.shape[2] * union.shape[3]
        assert sd["running_mean"].shape == (union.shape[1],)


# ---------------------------------------------------------------------------
# parse_args: happy paths
# ---------------------------------------------------------------------------

class TestParseArgsHappy:
    def test_all_options_explicit_with_forwarded_extras(self):
        """Happy path with every wrapper option given explicitly, plus
        forwarded builder extras: the wrapper must consume exactly its
        own six options and forward everything else verbatim and IN
        ORDER (the builder's argparse is order-sensitive for repeated
        options, so reordering extras would change the build)."""
        proc, parsed = _bash_parse([
            "--var-name", "tas",
            "--num-samples-per-shard", "2000",
            "--output-root", "/tmp/out",
            "--seed-list", "3 7",
            "--start-time", "2020-01-01T00:00:00",
            "--end-time", "2022-12-31T23:00:00",
            "--max-workers", "12", "--patch-size", "128",
        ])
        assert proc.returncode == 0, proc.stderr
        assert parsed["var_name"] == "tas"
        assert parsed["num_samples_per_shard"] == "2000"
        assert parsed["output_root"] == "/tmp/out"
        assert parsed["seed_list"] == "3 7"
        assert parsed["start_time"] == "2020-01-01T00:00:00"
        assert parsed["end_time"] == "2022-12-31T23:00:00"
        assert parsed["extra_args"] == ["--max-workers", "12",
                                        "--patch-size", "128"]

    def test_equals_form_is_equivalent_to_space_form(self):
        """``--opt=value`` must parse identically to ``--opt value``:
        users reasonably type both, and a form that silently lands in
        the forwarded extras would then be rejected by the BUILDER
        (which does not know the wrapper's options) with a confusing
        'unrecognized arguments' error."""
        proc, parsed = _bash_parse([
            "--var-name=tas",
            "--num-samples-per-shard=5",
            "--output-root=/tmp/out",
            "--seed-list=42",
            "--start-time=2021-01-01T00:00:00",
            "--end-time=2021-12-31T23:00:00",
        ])
        assert proc.returncode == 0, proc.stderr
        assert parsed["var_name"] == "tas"
        assert parsed["num_samples_per_shard"] == "5"
        assert parsed["seed_list"] == "42"
        assert parsed["start_time"] == "2021-01-01T00:00:00"
        assert parsed["end_time"] == "2021-12-31T23:00:00"
        assert parsed["extra_args"] == []

    def test_defaults_when_optional_flags_omitted(self):
        """Omitting all optional flags must yield the documented
        defaults: seed list '0 100' (the historical two-seed build) and
        the builder's own sampler window.  A silently changed default
        would alter WHICH times/seeds every default invocation builds -
        the single most surprising kind of regression for a data
        pipeline."""
        proc, parsed = _bash_parse([
            "--var-name", "tas",
            "--num-samples-per-shard", "10",
            "--output-root", "/tmp/out",
        ])
        assert proc.returncode == 0, proc.stderr
        assert parsed["seed_list"] == DEFAULT_SEED_LIST
        assert parsed["start_time"] == "2000-01-01T00:00:00"
        assert parsed["end_time"] == "2022-12-31T23:00:00"


# ---------------------------------------------------------------------------
# parse_args: boundary paths
# ---------------------------------------------------------------------------

class TestParseArgsBoundary:
    def test_single_seed_list(self):
        """A one-seed list is the degenerate boundary of the shard loop:
        it must not be dropped (zero shards = silent no-op success) nor
        duplicated."""
        _, parsed = _bash_parse(["--var-name", "tas",
                                 "--num-samples-per-shard", "1",
                                 "--output-root", "/tmp/out",
                                 "--seed-list", "0"])
        assert parsed["seed_list"] == "0"

    def test_seed_list_order_is_preserved(self):
        """Seeds must keep the caller's order (reverse, unordered, many):
        the shard builds run sequentially in list order, and any
        reordering/sorting would pair resume checkpoints and output
        filenames with the wrong build sequence."""
        _, parsed = _bash_parse(["--var-name", "tas",
                                 "--num-samples-per-shard", "1",
                                 "--output-root", "/tmp/out",
                                 "--seed-list", "100 0 7 3"])
        assert parsed["seed_list"] == "100 0 7 3"

    def test_seed_list_commas_and_extra_whitespace(self):
        """Comma-separated input ('0,100') and stray whitespace must be
        normalised, not rejected: ',' is the natural thing users type,
        and naive whitespace splitting would otherwise treat '0,100' as
        ONE non-integer token and fail, or split ' 0  100 ' wrongly."""
        _, parsed = _bash_parse(["--var-name", "tas",
                                 "--num-samples-per-shard", "1",
                                 "--output-root", "/tmp/out",
                                 "--seed-list", " 0 ,  100  "])
        assert parsed["seed_list"] == "0 100"

    def test_seed_list_leading_zeros_are_decimal_not_octal(self):
        """'08'/'09' must be seeds 8/9: bash arithmetic treats 08 as
        INVALID octal ('integer expression expected'), and an
        unnormalised pass-through would make the builder die on a seed
        the user never meant to be octal."""
        _, parsed = _bash_parse(["--var-name", "tas",
                                 "--num-samples-per-shard", "08",
                                 "--output-root", "/tmp/out",
                                 "--seed-list", "08 09"])
        assert parsed["seed_list"] == "8 9"
        assert parsed["num_samples_per_shard"] == "8"

    def test_output_root_with_spaces_is_accepted_verbatim(self):
        """Paths with spaces must survive: the wrapper quotes every
        expansion, and a validation that (incorrectly) rejected
        whitespace would break legitimate output locations."""
        _, parsed = _bash_parse(["--var-name", "tas",
                                 "--num-samples-per-shard", "1",
                                 "--output-root", "/tmp/my output dir"])
        assert parsed["output_root"] == "/tmp/my output dir"

    def test_var_name_with_digits_and_underscores(self):
        """Real BARRA2 names include digits, capitals and underscores
        (ta850, sfcWind, maxcolrefl) - the charset validation must not
        reject legitimate names while still blocking path-hostile ones
        (see the failure tests)."""
        for name in ("ta850", "sfcWind", "CAPE", "wsgsmax"):
            _, parsed = _bash_parse(["--var-name", name,
                                     "--num-samples-per-shard", "1",
                                     "--output-root", "/tmp/out"])
            assert parsed["var_name"] == name


# ---------------------------------------------------------------------------
# parse_args: failure paths
# ---------------------------------------------------------------------------

class TestParseArgsFailures:
    def test_missing_each_required_option(self):
        """Each of the three required options must be named in the error
        when absent - a generic 'usage' dump forces the user to re-read
        the whole help to find the typo."""
        _expect_usage_error(
            ["--num-samples-per-shard", "5", "--output-root", "/tmp/out"],
            "--var-name")
        _expect_usage_error(
            ["--var-name", "tas", "--output-root", "/tmp/out"],
            "--num-samples-per-shard")
        _expect_usage_error(
            ["--var-name", "tas", "--num-samples-per-shard", "5"],
            "--output-root")

    def test_all_required_options_missing(self):
        """Zero options at all: every missing option is listed at once
        (argparse behaviour) instead of one-at-a-time whack-a-mole."""
        _expect_usage_error([], "missing required option(s)",
                            "--var-name", "--num-samples-per-shard",
                            "--output-root")

    def test_old_positional_interface_is_rejected(self):
        """The retired positional interface (tas 2000 /out) must fail
        loudly, not be silently misinterpreted: positional tokens now
        land in the forwarded extras, so without the required-option
        check they would be handed to the builder as garbage."""
        _expect_usage_error(["tas", "2000", "/tmp/out"],
                            "missing required option(s)", "--var-name")

    def test_empty_seed_list(self):
        """An empty --seed-list would make the shard loop run ZERO
        times and the script exit 0 having built nothing - a silent
        no-op that looks like success.  Must be a usage error."""
        _expect_usage_error(["--var-name", "tas",
                             "--num-samples-per-shard", "5",
                             "--output-root", "/tmp/out",
                             "--seed-list", ""],
                            "--seed-list", "non-empty value")
        # whitespace-only slips past the value check but still names no
        # seed after normalisation
        _expect_usage_error(["--var-name", "tas",
                             "--num-samples-per-shard", "5",
                             "--output-root", "/tmp/out",
                             "--seed-list", "   "],
                            "--seed-list", "at least one shard seed")

    def test_non_integer_and_negative_seeds(self):
        """'abc'/'-1' seeds: the builder does np.random.default_rng(-1)
        deep inside the sampler, whose ValueError arrives after
        import-heavy startup and names neither the flag nor the value;
        the wrapper must reject them up-front with the flag named."""
        for bad in ("abc", "-1", "1.5", "1e3", "0x5"):
            _expect_usage_error(["--var-name", "tas",
                                 "--num-samples-per-shard", "5",
                                 "--output-root", "/tmp/out",
                                 "--seed-list", f"0 {bad}"],
                                "--seed-list", bad)

    def test_duplicate_seeds(self):
        """Duplicate seeds race their background zip/move steps onto the
        SAME <var>.<seed>.zarr.zip path: one shard is silently lost or
        interleaved into a corrupt zip while the script reports success.
        Must be a usage error at parse time."""
        _expect_usage_error(["--var-name", "tas",
                             "--num-samples-per-shard", "5",
                             "--output-root", "/tmp/out",
                             "--seed-list", "0 100 0"],
                            "duplicate seed 0")

    @pytest.mark.parametrize("bad", ["0", "-5", "2.5", "abc", "1e3"])
    def test_bad_num_samples_per_shard(self, bad):
        """A zero/negative/non-integer sample count: the builder only
        has a bare ``assert total_samples > 0`` (an AssertionError with
        no guidance, after argparse has already accepted e.g. '2.5' as
        an int and crashed later), so the wrapper must validate the
        value itself with a message naming the option."""
        _expect_usage_error(["--var-name", "tas",
                             "--num-samples-per-shard", bad,
                             "--output-root", "/tmp/out"],
                            "--num-samples-per-shard", bad)

    def test_option_value_may_not_swallow_the_next_flag(self):
        """'--var-name --num-samples-per-shard' must be an error: with
        lenient parsing the next FLAG becomes the value, the real
        option silently goes missing, and the user gets a confusing
        downstream failure instead of a pointed usage error (argparse
        rejects values starting with '-' for exactly this reason)."""
        _expect_usage_error(
            ["--var-name", "--num-samples-per-shard", "5",
             "--output-root", "/tmp/out"],
            "--var-name", "'--num-samples-per-shard'")
        _expect_usage_error(
            ["--var-name", "tas", "--num-samples-per-shard",
             "--output-root", "/tmp/out"],
            "--num-samples-per-shard", "'--output-root'")

    def test_missing_value_at_end_of_argv(self):
        """A dangling '--seed-list' at the end of the command line must
        be reported as a missing value, not crash with bash's
        'unbound variable' (set -u) which names neither the flag nor
        the problem."""
        _expect_usage_error(["--var-name", "tas",
                             "--num-samples-per-shard", "5",
                             "--output-root", "/tmp/out",
                             "--seed-list"],
                            "--seed-list", "non-empty value")

    def test_empty_equals_form_value(self):
        """'--output-root=' (empty value) must be rejected: normalising
        it away silently would turn it into a missing required option
        error - technically loud, but blaming the wrong option."""
        _expect_usage_error(["--var-name", "tas",
                             "--num-samples-per-shard", "5",
                             "--output-root="],
                            "--output-root", "non-empty value")

    @pytest.mark.parametrize("bad", ["ta s", "ta/850", "tas;rm", "tas\n850",
                                     "../evil", "."])
    def test_var_name_charset_rejected(self, bad):
        """The var name becomes both a directory component AND a zip
        filename (<out>/data/<var>.<seed>.zarr.zip): whitespace, '/',
        '..' or shell metacharacters would corrupt paths or escape the
        output tree.  The builder's own mapped-variable assert would
        catch most of these late (after ray import); the wrapper catches
        them in milliseconds."""
        _expect_usage_error(["--var-name", bad,
                             "--num-samples-per-shard", "5",
                             "--output-root", "/tmp/out"],
                            "--var-name")

    @pytest.mark.parametrize("owned", ["--var", "--total-samples", "--seed"])
    def test_wrapper_owned_builder_options_not_forwardable(self, owned):
        """Forwarding the builder options the wrapper manages under a
        different flag must be a usage error: argparse lets the LAST
        occurrence win, so a forwarded '--seed 5' (appended after the
        wrapper's own) would silently override the shard loop and build
        IDENTICAL shards for every seed in --seed-list - halving the
        dataset while every check still passes.  (--output-root /
        --start-time / --end-time share names with wrapper options and
        are consumed by the wrapper's own parser, so they simply set
        the wrapper's value; they cannot reach the extras.)"""
        _expect_usage_error(["--var-name", "tas",
                             "--num-samples-per-shard", "5",
                             "--output-root", "/tmp/out",
                             owned, "7"],
                            owned, "managed by this wrapper")


# ---------------------------------------------------------------------------
# --help / sourcing contract
# ---------------------------------------------------------------------------

class TestHelpAndSourcing:
    def test_help_lists_every_option_and_exit_zero(self):
        """--help must exit 0 and document all six wrapper options plus
        the defaults - it is the only offline specification of the CLI
        most users will ever read."""
        _requires_shell_tools()
        proc = subprocess.run(["bash", str(SCRIPT), "--help"],
                              capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0
        for token in ("--var-name", "--num-samples-per-shard",
                      "--output-root", "--seed-list", "--start-time",
                      "--end-time", DEFAULT_SEED_LIST):
            assert token in proc.stdout, proc.stdout

    def test_h_is_help(self):
        """-h is the conventional short form; missing it sends -h to
        the builder, which prints the BUILDER's help and exits 0
        without building anything - a silent no-op from the wrapper's
        perspective."""
        _requires_shell_tools()
        proc = subprocess.run(["bash", str(SCRIPT), "-h"],
                              capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0
        assert "--var-name" in proc.stdout

    def test_sourcing_does_not_start_a_build(self):
        """The main guard is the contract that lets these tests (and
        any future tooling) source the script for its parse_args
        function: without the guard, sourcing would run main and every
        unit test would attempt a real build."""
        _requires_shell_tools()
        code = f"source {shlex.quote(str(SCRIPT))}; echo GUARD_OK"
        proc = subprocess.run(["bash", "-c", code],
                              capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stderr
        assert "GUARD_OK" in proc.stdout


# ---------------------------------------------------------------------------
# CLI contract pinned to the builder
# ---------------------------------------------------------------------------

class TestCliContractPinnedToBuilder:
    def test_time_defaults_equal_builder_sampler_defaults(self, monkeypatch):
        """The wrapper's --start-time/--end-time defaults MUST equal the
        builder's own sampler-window defaults: the wrapper always
        forwards them explicitly, so a drift (e.g. someone edits one
        side only) would silently change which times every
        default-invocation samples - the worst kind of training-data
        regression because nothing fails."""
        import training_data_builder.build_training_set as bts

        captured = {}
        monkeypatch.setattr(
            bts, "build_training_set",
            lambda args: captured.update(vars(args)))
        bts.main(["--var", "tas", "--total-samples", "1",
                  "--output-root", "/unused"])

        _, parsed = _bash_parse(["--var-name", "tas",
                                 "--num-samples-per-shard", "1",
                                 "--output-root", "/unused"])
        assert parsed["start_time"] == captured["start_time"]
        assert parsed["end_time"] == captured["end_time"]


# ---------------------------------------------------------------------------
# End-to-end through the REAL script (uv stubbed)
# ---------------------------------------------------------------------------

class TestEntrypointEndToEnd:
    """Full executions of the real bash entrypoint with `uv` replaced
    by a stub that (a) records every invocation and (b) creates a REAL
    tiny zarr store, so the zip + verify stages exercise genuine zarr
    and zip code paths without ray, the VAE checkpoint or /g/data."""

    def test_two_seed_sharded_build_with_defaults_and_extras(
            self, tmp_path):
        """The happy path end-to-end: seeds from --seed-list are built
        one shard each IN ORDER; the time defaults are forwarded
        explicitly to every shard; extras (--max-workers) are forwarded
        verbatim; each store is zipped INCLUDING the dotfile metadata
        (the 'zip *' corruption gotcha), verified through ZipStore and
        moved to <out>/data/<var>.<seed>.zarr.zip; the per-seed running
        stats are merged into one pooled state installed in
        <out>/stats/ (replacing the stale file planted below); the temp
        build tree is cleaned up.  Defect risk: any quoting/loop/
        ordering bug in bash produces shards at wrong paths or silently
        skips seeds, and only a full run catches it."""
        _requires_shell_tools()
        bin_dir, log = _make_fake_uv(tmp_path)
        out_dir = tmp_path / "out dir"  # spaces: exercises the quoting
        # a stale stats file from a previous run: the merge must
        # REPLACE it, not merge into it or leave it behind
        (out_dir / "stats").mkdir(parents=True)
        (out_dir / "stats" / "tas_inp.pt").write_bytes(
            b"stale garbage from a previous run")
        proc = _run_entrypoint(
            ["--var-name", "tas", "--num-samples-per-shard", "3",
             "--output-root", str(out_dir), "--seed-list", "3 7",
             "--max-workers", "2"],
            bin_dir=bin_dir, log=log, cwd=tmp_path)
        assert proc.returncode == 0, (proc.stdout, proc.stderr)

        invocations = _read_invocations(log)
        builds = _builder_invocations(invocations)
        verifies = [a for a in invocations if "-c" in a]
        merges = _merge_invocations(invocations)
        assert len(builds) == 2, invocations
        assert len(verifies) == 2, invocations
        assert len(merges) == 1, invocations

        out_abs = os.path.realpath(str(out_dir))
        tmp_tree = f"{out_abs}_tas"
        for seed, build in zip(("3", "7"), builds):
            # the wrapper's own options, in the exact values the loop
            # must pass for THIS shard
            assert build[build.index("--seed") + 1] == seed
            assert build[build.index("--var") + 1] == "tas"
            assert build[build.index("--total-samples") + 1] == "3"
            assert build[build.index("--output-root") + 1] == tmp_tree
            assert build[build.index("--start-time") + 1] == \
                "2000-01-01T00:00:00"
            assert build[build.index("--end-time") + 1] == \
                "2022-12-31T23:00:00"
            # forwarded extra, verbatim
            assert build[build.index("--max-workers") + 1] == "2"
            # uv is always pointed at the script's own repo, whatever
            # the cwd was (the --directory mitigation)
            assert build[build.index("--directory") + 1] == \
                str(SCRIPT.parents[1])

        # the merge step: invoked ONCE after all shards, pointed at
        # every per-seed stats dir in --seed-list order, installing
        # into <output_root>/stats
        merge = merges[0]
        assert merge[merge.index("--var-name") + 1] == "tas"
        assert merge[merge.index("--output-dir") + 1] == \
            os.path.join(out_abs, "stats")
        assert merge[merge.index("--shard-stats-dirs") + 1:
                     merge.index("--output-dir")] == \
            [f"{tmp_tree}/stats_3", f"{tmp_tree}/stats_7"]
        assert "merged running stats for 'tas'" in proc.stdout

        zip_paths = [out_dir / "data" / f"tas.{seed}.zarr.zip"
                     for seed in (3, 7)]
        for seed, zip_path in zip((3, 7), zip_paths):
            assert zip_path.is_file(), \
                f"shard zip for seed {seed} missing:\n{proc.stdout}"
            # zarr v2 metadata lives in dotfiles: a zip that skipped
            # them cannot be reopened (the original template's bug)
            names = zipfile.ZipFile(zip_path).namelist()
            assert ".zgroup" in names
            assert "input/.zarray" in names
            ds = zarr.open_group(ZipStore(str(zip_path), mode="r"),
                                 mode="r")
            assert ds["input"].shape[0] > 0
            # the stub tagged the store with the seed that built it:
            # proves shard<->seed pairing, not just file existence
            assert int(ds["input"][0, 0, 0, 0]) == seed
            assert f"verified tas.{seed}.zarr.zip" in proc.stdout

        # THE merged-stats contract: one pooled state over BOTH shards'
        # rows (2 shards x 3 samples), installed in <out>/stats/ and
        # replacing the stale planted file
        _assert_merged_stats_match_oracle(out_dir, "tas", zip_paths,
                                          num_samples_per_shard=3)

        assert not Path(tmp_tree).exists(), \
            "temp build tree must be cleaned up on success"

    def test_single_seed_build(self, tmp_path):
        """Boundary of the shard loop: exactly one seed must produce
        exactly one build, one verify and one output zip - a loop or
        pid-array bug at size 1 (e.g. mishandled single-element arrays
        under set -u) would silently build nothing or hang on wait.
        The merge boundary too: one shard must merge to a state equal
        to that shard's own statistics (merge-with-empty is the
        identity)."""
        _requires_shell_tools()
        bin_dir, log = _make_fake_uv(tmp_path)
        out_dir = tmp_path / "out"
        proc = _run_entrypoint(
            ["--var-name", "tas", "--num-samples-per-shard", "1",
             "--output-root", str(out_dir), "--seed-list", "42",
             "--start-time", "2021-06-01T00:00:00",
             "--end-time", "2021-06-30T23:00:00"],
            bin_dir=bin_dir, log=log, cwd=tmp_path)
        assert proc.returncode == 0, (proc.stdout, proc.stderr)

        invocations = _read_invocations(log)
        builds = _builder_invocations(invocations)
        assert len(builds) == 1, invocations
        assert len(_merge_invocations(invocations)) == 1, invocations
        assert builds[0][builds[0].index("--seed") + 1] == "42"
        assert builds[0][builds[0].index("--start-time") + 1] == \
            "2021-06-01T00:00:00"
        assert builds[0][builds[0].index("--end-time") + 1] == \
            "2021-06-30T23:00:00"
        zip_path = out_dir / "data" / "tas.42.zarr.zip"
        assert zip_path.is_file()
        _assert_merged_stats_match_oracle(out_dir, "tas", [zip_path],
                                          num_samples_per_shard=1)

    def test_failed_builder_aborts_the_entrypoint(self, tmp_path):
        """Failure path: a failing shard build must abort the whole
        entrypoint with a non-zero status (set -e) and leave NO output
        zips - without it, a half-built shard set would look like a
        complete one."""
        _requires_shell_tools()
        bin_dir, log = _make_fake_uv(tmp_path)
        out_dir = tmp_path / "out"
        proc = _run_entrypoint(
            ["--var-name", "tas", "--num-samples-per-shard", "3",
             "--output-root", str(out_dir), "--seed-list", "0 100"],
            bin_dir=bin_dir, log=log, cwd=tmp_path,
            env_extra={"FAKE_UV_FAIL_BUILDS": "1"})
        assert proc.returncode != 0
        assert not (out_dir / "data").exists() or \
            not any((out_dir / "data").iterdir()), \
            "no shard zip may appear when the build fails"
        # exactly the FIRST shard's build was attempted (sequential
        # loop; the second seed must never start)
        builds = _builder_invocations(_read_invocations(log))
        assert len(builds) == 1 and \
            builds[0][builds[0].index("--seed") + 1] == "0"

    def test_failed_verify_propagates_through_wait(self, tmp_path):
        """Failure path for the per-pid wait: a zip/verify failure
        happens in a BACKGROUND subshell, and a bare `wait` returns 0
        even when background jobs fail (measured on bash 4.4) - the
        entrypoint would then print 'done' and exit 0 while the shard
        never landed in <out>/data.  The per-pid wait must propagate
        the failure as a non-zero exit - and the merge step must then
        never run: no stats may be installed for an incomplete shard
        set."""
        _requires_shell_tools()
        bin_dir, log = _make_fake_uv(tmp_path)
        out_dir = tmp_path / "out"
        proc = _run_entrypoint(
            ["--var-name", "tas", "--num-samples-per-shard", "1",
             "--output-root", str(out_dir), "--seed-list", "0"],
            bin_dir=bin_dir, log=log, cwd=tmp_path,
            env_extra={"FAKE_UV_FAIL_VERIFY": "1"})
        assert proc.returncode != 0, \
            "a failed background verify must not exit 0 (bare-wait bug)"
        assert not (out_dir / "data" / "tas.0.zarr.zip").exists(), \
            "the failed shard's zip must not be moved into the output"
        assert not (out_dir / "stats").exists(), \
            "no merged stats may be installed when a shard failed"
        assert _merge_invocations(_read_invocations(log)) == []

    def test_failed_merge_aborts_the_entrypoint(self, tmp_path):
        """Failure path for the merge step: a shard whose stats file is
        loadable but describes 0 samples (a torn/lost file in disguise)
        must make the REAL merge CLI fail, and the entrypoint must
        propagate that as a non-zero exit WITHOUT installing any stats
        - stats that silently describe less data than data/ contains is
        exactly the defect the merger's fail-loud contract exists to
        prevent.  The already-landed zips stay (the merge runs after
        the zip/verify wait), so the operator can see what happened."""
        _requires_shell_tools()
        bin_dir, log = _make_fake_uv(tmp_path)
        out_dir = tmp_path / "out"
        proc = _run_entrypoint(
            ["--var-name", "tas", "--num-samples-per-shard", "1",
             "--output-root", str(out_dir), "--seed-list", "0"],
            bin_dir=bin_dir, log=log, cwd=tmp_path,
            env_extra={"FAKE_UV_ZERO_BATCH_STATS": "1"})
        assert proc.returncode != 0, \
            "a failed stats merge must not exit 0"
        # the shard's zip had already landed; only the stats
        # installation is aborted
        assert (out_dir / "data" / "tas.0.zarr.zip").is_file()
        assert not (out_dir / "stats").exists(), \
            "no stats may be installed when the merge fails"
        assert "0 samples" in proc.stderr
        assert len(_merge_invocations(_read_invocations(log))) == 1


# ---------------------------------------------------------------------------
# The stale-ray teardown guard between seeds
# ---------------------------------------------------------------------------


class TestRayTeardownGuard:
    """The entrypoint's _wait_for_ray_teardown guard (the belt behind
    the builder's verified teardown).

    Defect risk: without it, a ray process of seed N that outlives
    seed N's builder (a D-state straggler of the shutdown - this ray
    build's own comments describe the GCS surviving SIGKILL in its
    RocksDB fsync) is still alive when seed N+1 starts: two clusters
    then overlap (their 12-worker VAE memory footprints stack past the
    PBS cgroup limit), and any tool that still uses ray's legacy
    machine-wide discovery reattaches to the half-dead cluster and
    dies with it - the multi-seed unclean-shutdown crash.

    The fake 'ray processes' here are python sleepers whose argv
    carries ``$RAY_TEMP_DIR/<session>`` - exactly the marker every
    real ray subprocess carries (its session dir) and the only one the
    guard matches on.
    """

    @staticmethod
    def _guard_env(tmp_path):
        """A per-test $TMPDIR so RAY_TEMP_DIR (set by the sourced
        script from $TMPDIR) is isolated from any real ray state."""
        env = dict(os.environ)
        fake_tmp = tmp_path / "faketmp"
        (fake_tmp / "ray").mkdir(parents=True)
        env["TMPDIR"] = str(fake_tmp)
        return env, fake_tmp / "ray"

    @staticmethod
    def _fake_ray_proc(ray_dir, session, lifetime):
        return subprocess.Popen(
            [sys.executable, "-c",
             f"import time; time.sleep({lifetime})",
             f"{ray_dir}/{session}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _run_guard(self, code, env, timeout=180):
        """Source the entrypoint in a bash and run ``code`` (which may
        call the guard functions); the sourced script sets
        set -euo pipefail, so a non-zero guard exit aborts the shell."""
        full = f"source {shlex.quote(str(SCRIPT))}; {code}"
        return subprocess.run(["bash", "-c", full], capture_output=True,
                              text=True, env=env, timeout=timeout)

    def test_guard_passes_immediately_when_nothing_left(self, tmp_path):
        """Happy fast path (the common case: the builder's own verified
        teardown already finished): no stragglers -> the guard returns
        0 without waiting out the timeout."""
        env, ray_dir = self._guard_env(tmp_path)
        before = tmp_path / "before"
        before.write_text("")
        proc = self._run_guard(
            f'before={shlex.quote(str(before))}\n'
            f"t0=$SECONDS\n"
            f'_wait_for_ray_teardown "seed 0" 60 "$before"\n'
            f'echo "rc-ok elapsed=$((SECONDS - t0))"', env)
        assert proc.returncode == 0, (proc.stdout, proc.stderr)
        elapsed = int(re.search(r"elapsed=(\d+)", proc.stdout).group(1))
        assert elapsed < 5, f"guard should not wait: {proc.stdout}"

    def test_guard_waits_for_a_self_exiting_straggler(self, tmp_path):
        """Happy path with a straggler that dies on its own (the
        usual case: the fate-sharing cascade finishes a second after
        the builder exited): the guard must WAIT (not kill) and pass
        once the process is gone - well inside the timeout."""
        env, ray_dir = self._guard_env(tmp_path)
        before = tmp_path / "before"
        before.write_text("")
        fake = self._fake_ray_proc(ray_dir, "session_late", 2)
        time.sleep(0.3)  # let the process become visible to /proc
        proc = self._run_guard(
            f'before={shlex.quote(str(before))}\n'
            f"t0=$SECONDS\n"
            f'_wait_for_ray_teardown "seed 0" 60 "$before"\n'
            f'echo "rc-ok elapsed=$((SECONDS - t0))"', env)
        try:
            assert proc.returncode == 0, (proc.stdout, proc.stderr)
            elapsed = int(re.search(r"elapsed=(\d+)", proc.stdout).group(1))
            assert 1 <= elapsed < 15, \
                f"guard waited for the self-exit, not the timeout: {proc.stdout}"
            assert "SIGKILLing" not in proc.stderr, \
                "a self-exiting straggler must not be killed"
        finally:
            fake.kill()
            fake.wait()

    def test_guard_kills_a_lingering_straggler_after_timeout(self, tmp_path):
        """Failure path: a straggler that outlives the timeout (a
        D-state process) must be SIGKILLed by the guard, which then
        passes - the next seed must not start on top of it."""
        env, ray_dir = self._guard_env(tmp_path)
        before = tmp_path / "before"
        before.write_text("")
        fake = self._fake_ray_proc(ray_dir, "session_stuck", 300)
        time.sleep(0.3)  # let the process become visible to /proc
        try:
            proc = self._run_guard(
                f'before={shlex.quote(str(before))}\n'
                f"t0=$SECONDS\n"
                f'_wait_for_ray_teardown "seed 0" 2 "$before"\n'
                f'echo "rc-ok elapsed=$((SECONDS - t0))"', env)
            assert proc.returncode == 0, (proc.stdout, proc.stderr)
            assert "SIGKILLing" in proc.stderr, proc.stderr
            assert fake.poll() is not None, \
                "the lingering straggler must be SIGKILLed"
            elapsed = int(re.search(r"elapsed=(\d+)", proc.stdout).group(1))
            assert elapsed < 15, f"kill must follow the timeout, {proc.stdout}"
        finally:
            fake.kill()
            fake.wait()

    def test_guard_never_touches_preexisting_processes(self, tmp_path):
        """Boundary: a cluster that predates the seed (in the BEFORE
        snapshot) must NEVER be killed - on a shared dev machine that
        is the user's own `ray start` cluster, and destroying it would
        be far worse than the straggler it protects against.  The
        straggler of the seed itself is still cleaned up."""
        env, ray_dir = self._guard_env(tmp_path)
        before = tmp_path / "before"
        # the foreign process is up BEFORE the seed runs: the baseline
        # snapshot (taken while only it exists) must contain it ...
        foreign = self._fake_ray_proc(ray_dir, "session_foreign", 300)
        probed = self._run_guard("_ray_pids_of_this_job", env)
        pids = [ln for ln in probed.stdout.splitlines()
                if ln.strip().isdigit()]
        before.write_text("\n".join(pids) + "\n")
        # ... and the seed's own straggler (started after the snapshot)
        # must not:
        thisseed = self._fake_ray_proc(ray_dir, "session_thisseed", 300)
        time.sleep(0.3)  # let the process become visible to /proc
        try:
            assert str(foreign.pid) in pids
            assert str(thisseed.pid) not in pids
            proc = self._run_guard(
                f'before={shlex.quote(str(before))}\n'
                f'_wait_for_ray_teardown "seed 0" 2 "$before"\n'
                f"echo rc-ok", env)
            assert proc.returncode == 0, (proc.stdout, proc.stderr)
            assert thisseed.poll() is not None, \
                "the seed's own straggler must be cleaned up"
            assert foreign.poll() is None, \
                "a pre-existing cluster must never be touched"
        finally:
            foreign.kill()
            foreign.wait()
            thisseed.kill()
            thisseed.wait()

    def test_guard_aborts_when_sigkill_cannot_reap(self, tmp_path):
        """Boundary/failure: a process that survives SIGKILL (only D
        state can do that) must make the guard ABORT the run (exit 2,
        message naming the pids) - starting the next seed on top of a
        half-dead cluster is exactly the crash this guard exists to
        prevent.  The unkillable process is simulated by pointing the
        pid probe at pid 1 (init): kill -9 fails with EPERM for a
        non-root user and the process is, of course, still there."""
        env, ray_dir = self._guard_env(tmp_path)
        before = tmp_path / "before"
        before.write_text("")
        proc = self._run_guard(
            f'before={shlex.quote(str(before))}\n'
            f'_ray_pids_of_this_job() {{ echo 1; }}\n'
            f'_wait_for_ray_teardown "seed 0" 1 "$before"', env)
        assert proc.returncode == 2, (proc.stdout, proc.stderr)
        assert "could not terminate stale ray processes" in proc.stderr
        assert "seed 0" in proc.stderr

    @pytest.mark.ray
    def test_two_seeds_real_clusters_never_overlap(self, synth_tree,
                                                   tmp_path):
        """THE production topology, end to end: two seeds through the
        REAL entrypoint with REAL builder processes (real ray
        clusters, real teardowns, real guard) - the exact loop in
        which the unclean-shutdown crash happened.  Defect risk: the
        stub-uv tests above prove the bash wiring but cannot prove the
        cluster lifecycle; this one does.  Contract: both shards land
        and verify, the guard serialises the clusters (no WARNING /
        SIGKILL on a healthy run - each builder's own teardown
        finishes inside the wait), and after the entrypoint returns
        the machine-wide ray process set is exactly what it was
        before (no stale cluster for a hypothetical third seed)."""
        _requires_shell_tools()
        if shutil.which("uv") is None:
            pytest.skip("uv not available - the real entrypoint needs it")
        from helpers import find_ray_processes

        out_dir = tmp_path / "out"
        env = dict(os.environ)
        env.update(synth_tree["env"])
        env.update({"TDB_USE_TINY_VAE": "1",
                    "RAY_ENABLE_UV_RUN_RUNTIME_ENV": "0",
                    "OMP_NUM_THREADS": "4"})
        before = find_ray_processes()
        proc = subprocess.run(
            ["bash", str(SCRIPT),
             "--var-name", "tas", "--num-samples-per-shard", "2",
             "--output-root", str(out_dir), "--seed-list", "0 1",
             "--max-workers", "2", "--patch-size", "64",
             "--start-time", "2022-01-01T00:00:00",
             "--end-time", "2022-01-01T02:00:00",
             "--shape-probe-time", "2022-01-01T01:00:00"],
            cwd=tmp_path, capture_output=True, text=True, env=env,
            timeout=900)
        assert proc.returncode == 0, (proc.stdout[-4000:], proc.stderr[-2000:])
        # the guard's own warnings (not ray's benign startup ones):
        # a healthy run must not leave stragglers for the guard to kill
        assert "still alive after" not in proc.stderr, proc.stderr
        assert "SIGKILLing" not in proc.stderr, proc.stderr
        for seed in (0, 1):
            zip_path = out_dir / "data" / f"tas.{seed}.zarr.zip"
            assert zip_path.is_file()
            ds = zarr.open_group(ZipStore(str(zip_path), mode="r"), mode="r")
            assert ds["input"].shape == (2, 192, 32, 32)
            assert ds["target"].shape == (2, 64, 32, 32)
        time.sleep(1)
        after = find_ray_processes()
        leftovers = {pid: after[pid][:3] for pid in set(after) - set(before)}
        assert not leftovers, \
            f"the entrypoint left ray processes behind: {leftovers}"

    def test_pid_probe_is_scoped_to_this_job(self, tmp_path):
        """Boundary: the probe matches (same uid) processes carrying
        THIS job's ray temp dir in their argv - and only those: a
        process under a different temp dir, or without the marker,
        must not match (it could be another user's / job's cluster on
        a shared machine)."""
        env, ray_dir = self._guard_env(tmp_path)
        marker = self._fake_ray_proc(ray_dir, "session_mine", 300)
        other_dir = tmp_path / "other" / "ray"
        other_dir.mkdir(parents=True)
        foreign_dir = self._fake_ray_proc(other_dir, "session_other", 300)
        plain = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(300)"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.3)  # let the processes become visible to /proc
        try:
            probed = self._run_guard("_ray_pids_of_this_job", env)
            pids = set(probed.stdout.split())
            assert str(marker.pid) in pids
            assert str(foreign_dir.pid) not in pids, \
                "a process under a different ray temp dir must not match"
            assert str(plain.pid) not in pids, \
                "a process without the ray temp dir must not match"
        finally:
            for p in (marker, foreign_dir, plain):
                p.kill()
                p.wait()
