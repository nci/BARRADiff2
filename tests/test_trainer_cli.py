"""Tests for the trainer CLI: config loading and CLI overrides.

The trainer's contract: built-in defaults < config file (``--config``)
< command-line flags (argparse lets the last occurrence win, so the CLI
always overrides the file).  The flags are GENERATED from the validated
:class:`~configs.config.TrainerConfig` model - one flag per field - so
a typo'd flag or an out-of-range value must fail loudly (a config key
that silently does nothing is the classic silent-experiment failure).

Defect risks mitigated:

* **precedence**: a CLI flag that cannot override the config file (or
  worse, the file overriding the CLI) silently trains a different run
  than the operator typed;
* **external config files**: a config outside the repository must still
  import ``TrainerConfig`` (the loader puts the codebase on sys.path);
* **type coercion**: 'none' literals for optional fields, two-value
  tuples, boolean ``--flag/--no-flag`` pairs - all the argparse edge
  shapes a generated parser must get right;
* **validation**: an inconsistent schedule or an unknown field must
  fail before any compute starts.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

CODEBASE_ROOT = Path(__file__).resolve().parents[1]

from configs.config import TrainerConfig, load_config
from trainer import build_parser, main, merge_config


class TestFlagGeneration:
    def test_every_config_field_has_a_flag(self):
        """One flag per TrainerConfig field (dash-named): a field added
        to the model without a flag silently becomes un-overridable
        from the CLI."""
        parser = build_parser()
        flag_names = {a.dest for a in parser._actions if a.dest != 'help'}
        for field in TrainerConfig.model_fields:
            assert field in flag_names, field

    def test_defaults_do_not_leak_into_the_namespace(self):
        """Flags not passed must be absent from the parsed namespace
        (SUPPRESS), not equal to the model defaults - that absence is
        exactly how 'CLI overrides config' distinguishes an explicit
        override from an untouched default."""
        args = build_parser().parse_args([])
        assert vars(args) == {'config': None}

    def test_help_lists_every_field(self):
        proc = subprocess.run(
            [sys.executable, str(CODEBASE_ROOT / "trainer.py"), "--help"],
            capture_output=True, text=True, timeout=120,
            cwd=str(CODEBASE_ROOT))
        assert proc.returncode == 0
        for field in TrainerConfig.model_fields:
            assert f"--{field.replace('_', '-')}" in proc.stdout, field


class TestPrecedence:
    def test_cli_overrides_config_file(self, tmp_path):
        """THE precedence contract: the same config file, two different
        CLI values -> two different resolved configs."""
        config = tmp_path / "run.py"
        config.write_text(
            "from configs.config import TrainerConfig\n"
            "def build_config() -> TrainerConfig:\n"
            "    return TrainerConfig(total_training_steps=100, seed=7)\n")
        cfg = load_config(str(config))
        assert cfg.total_training_steps == 100

        parser = build_parser()
        args = parser.parse_args(["--config", str(config),
                                  "--total-training-steps", "50"])
        overrides = {k: v for k, v in vars(args).items() if k != "config"}
        merged = TrainerConfig(**{**cfg.model_dump(), **overrides})
        assert merged.total_training_steps == 50
        assert merged.seed == 7  # untouched fields keep the file's value

    def test_config_file_overrides_defaults(self, tmp_path):
        config = tmp_path / "run.py"
        config.write_text(
            "from configs.config import TrainerConfig\n"
            "def build_config() -> TrainerConfig:\n"
            "    return TrainerConfig(base_lr=0.02)\n")
        cfg = load_config(str(config))
        assert cfg.base_lr == 0.02
        assert cfg.model_hidden == TrainerConfig().model_hidden

    def test_no_config_uses_model_defaults(self):
        parser = build_parser()
        args = parser.parse_args(["--seed", "3"])
        overrides = {k: v for k, v in vars(args).items() if k != "config"}
        merged = TrainerConfig(**{**TrainerConfig().model_dump(), **overrides})
        assert merged.seed == 3
        assert merged.total_training_steps == TrainerConfig().total_training_steps


class TestExternalConfigFile:
    def test_config_outside_the_repo_imports_trainer_config(self, tmp_path):
        """A config file anywhere on the filesystem must be able to
        ``from configs.config import TrainerConfig`` - the loader
        injects the codebase path before executing the file."""
        external = tmp_path / "external" / "my_run.py"
        external.parent.mkdir()
        external.write_text(
            "from configs.config import TrainerConfig\n"
            "def build_config() -> TrainerConfig:\n"
            "    return TrainerConfig(run_dir='/tmp/x', total_training_steps=5)\n")
        cfg = load_config(str(external))
        assert cfg.total_training_steps == 5

    def test_short_form_import_also_works(self, tmp_path):
        """``from config import TrainerConfig`` (the short module alias)
        must resolve to the same class."""
        external = tmp_path / "short.py"
        external.write_text(
            "from config import TrainerConfig\n"
            "def build_config() -> TrainerConfig:\n"
            "    return TrainerConfig(total_training_steps=9)\n")
        cfg = load_config(str(external))
        assert isinstance(cfg, TrainerConfig)
        assert cfg.total_training_steps == 9

    def test_missing_build_config_factory_rejected(self, tmp_path):
        bad = tmp_path / "bad.py"
        bad.write_text("x = 1\n")
        with pytest.raises(TypeError, match="build_config"):
            load_config(str(bad))

    def test_wrong_return_type_rejected(self, tmp_path):
        bad = tmp_path / "bad.py"
        bad.write_text(
            "def build_config():\n    return {'not': 'a config'}\n")
        with pytest.raises(TypeError, match="TrainerConfig"):
            load_config(str(bad))

    def test_missing_file_rejected(self, tmp_path):
        with pytest.raises(RuntimeError, match="not found"):
            load_config(str(tmp_path / "nope.py"))

    def test_unknown_field_rejected_by_strict_model(self, tmp_path):
        """extra='forbid': a typo'd config key must fail at load time
        (a silently-ignored key trains a different run than written)."""
        bad = tmp_path / "typo.py"
        bad.write_text(
            "from configs.config import TrainerConfig\n"
            "def build_config() -> TrainerConfig:\n"
            "    return TrainerConfig(totl_training_steps=5)\n")
        with pytest.raises(Exception):
            load_config(str(bad))

    def test_example_config_builds_and_validates(self):
        """The shipped example must stay loadable and internally
        consistent (it is the copy-paste starting point for users)."""
        cfg = load_config(str(CODEBASE_ROOT / "configs" / "example_config.py"))
        cfg.validate_schedule()
        assert cfg.total_training_steps > cfg.lr_warmup_steps


class TestValueCoercion:
    def test_optional_field_accepts_none_literal(self):
        parser = build_parser()
        args = parser.parse_args(["--lr-decay-steps", "none"])
        assert args.lr_decay_steps is None

    def test_mixed_precision_choices(self):
        parser = build_parser()

        def merged(argv):
            args = parser.parse_args(argv)
            return merge_config(TrainerConfig(), args)

        assert merged(["--mixed-precision-dtype",
                       "bfloat16"]).mixed_precision_dtype == "bfloat16"
        # 'none' resets the optional field to None through the merge
        assert merged(["--mixed-precision-dtype",
                       "none"]).mixed_precision_dtype is None
        with pytest.raises(SystemExit):
            parser.parse_args(["--mixed-precision-dtype", "int8"])

    def test_boolean_optional_flags(self):
        parser = build_parser()
        assert parser.parse_args(["--force-finite"]).force_finite is True
        assert parser.parse_args(["--no-force-finite"]).force_finite is False
        assert parser.parse_args(["--ema-cpu-offload"]).ema_cpu_offload is True

    def test_tuple_field_takes_two_values(self):
        parser = build_parser()
        args = parser.parse_args(["--optimizer-betas", "0.8", "0.95"])
        merged = TrainerConfig(**{**TrainerConfig().model_dump(), **{
            k: v for k, v in vars(args).items() if k != "config"}})
        assert merged.optimizer_betas == (0.8, 0.95)

    def test_unknown_flag_rejected(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["--not-a-flag", "1"])

    def test_schedule_validation_rejects_inconsistent_runs(self):
        """The merged config must go through the model's schedule
        validation - warmup + decay longer than the run is a config
        typo that must abort before any compute."""
        with pytest.raises(ValueError, match="stable phase"):
            cfg = TrainerConfig(total_training_steps=10,
                                lr_warmup_steps=6, lr_decay_steps=6)
            cfg.validate_schedule()


class TestKeepNLatestCheckpointsCli:
    """The bounded-checkpoint-history knob: the operator must be able
    to set it from the CLI and from a config file (and disable it with
    'none'), with the model default 5 - a 450k-step run at ~34 GB per
    checkpoint would otherwise write ~6 TB of checkpoints."""

    def test_default_is_five(self):
        """The default retention must be 5 - large enough to ride out
        a couple of broken checkpoints, small enough to bound the
        output footprint."""
        assert TrainerConfig().keep_n_latest_checkpoints == 5

    def test_flag_parses_int_and_none(self):
        """Happy + escape-hatch paths: an explicit budget parses as
        int; the 'none' literal disables pruning entirely (keep every
        checkpoint)."""
        parser = build_parser()
        assert parser.parse_args(
            ["--keep-n-latest-checkpoints", "3"]).keep_n_latest_checkpoints == 3
        assert parser.parse_args(
            ["--keep-n-latest-checkpoints", "none"]).keep_n_latest_checkpoints \
            is None

    def test_cli_overrides_the_config_file(self, tmp_path):
        """Precedence: the config file carries the experiment, the CLI
        must be able to override the retention per invocation without
        editing the file (and the file must beat the default)."""
        config = tmp_path / "run.py"
        config.write_text(
            "from configs.config import TrainerConfig\n"
            "def build_config() -> TrainerConfig:\n"
            "    return TrainerConfig(keep_n_latest_checkpoints=2)\n")
        cfg = load_config(str(config))
        assert cfg.keep_n_latest_checkpoints == 2

        args = build_parser().parse_args(
            ["--config", str(config), "--keep-n-latest-checkpoints", "7"])
        assert merge_config(cfg, args).keep_n_latest_checkpoints == 7
        args = build_parser().parse_args(
            ["--config", str(config), "--keep-n-latest-checkpoints", "none"])
        assert merge_config(cfg, args).keep_n_latest_checkpoints is None

    def test_non_positive_values_rejected(self):
        """Failure path: 0 or negative budgets would delete EVERY
        checkpoint (including the one just written) - pydantic must
        reject them at config-resolution time, not mid-run."""
        for bad in (0, -3):
            with pytest.raises(Exception):
                TrainerConfig(keep_n_latest_checkpoints=bad)
        with pytest.raises(Exception):
            TrainerConfig(keep_n_latest_checkpoints="banana")

    def test_unprovided_flag_stays_absent_from_namespace(self):
        """SUPPRESS semantics: the flag must not leak its default into
        the namespace - a leaked default would silently override a
        config file that sets a different retention."""
        args = build_parser().parse_args([])
        assert "keep_n_latest_checkpoints" not in vars(args)

    def test_resolved_config_carries_the_value_to_the_loop(self):
        """The value must survive trainer.main's field-by-field handoff
        (training_loop(**cfg.model_dump())) in both the default and
        the explicitly-set case."""
        assert TrainerConfig().model_dump()["keep_n_latest_checkpoints"] == 5
        args = build_parser().parse_args(["--keep-n-latest-checkpoints", "9"])
        merged = merge_config(TrainerConfig(), args)
        assert merged.model_dump()["keep_n_latest_checkpoints"] == 9


class TestMainStartup:
    def test_main_rejects_missing_dataset_before_training(self, tmp_path):
        """A run without a dataset must fail loudly in the training
        loop's entry validation - the one argument with no default."""
        with pytest.raises(ValueError, match="dataset_path is required"):
            main(["--run-dir", str(tmp_path / "run")])
