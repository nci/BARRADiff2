"""Tests for the ``gradient_checkpointing`` trainer setting and the
config -> training-loop plumbing contract.

``TrainerConfig.gradient_checkpointing`` is the operator-facing switch
for the per-block activation checkpointing of
``tests/test_gradient_checkpointing.py``: the pilot's 2.136B run needs
it (measured ~27.7 GB peak with it vs >32 GB without on the 32 GB
V100s), so it must be settable from BOTH a config file (the pilot's
``config.py`` sets it) and the command line (a per-invocation override
of the file's value).

Pinned here, each with the defect it guards against:

* **flag generation**: the field must arrive as a boolean-optional
  argparse flag (``--gradient-checkpointing`` /
  ``--no-gradient-checkpointing``) with SUPPRESS semantics - a field
  without a flag silently becomes un-overridable, and a leaked default
  silently overrides the config file (the CLI-overrides-config
  contract is the launcher's core promise);
* **precedence**: an explicitly-passed CLI flag must beat the config
  file's value in BOTH directions;
* **typing**: the field is genuinely bool - not ``Any`` - so garbage
  fails at validation time, not at ``set_gradient_checkpointing`` time
  deep into the run;
* **the field <-> training-loop signature contract**: ``trainer.main``
  calls ``training_loop(**cfg.model_dump())``; every TrainerConfig
  field MUST be a training-loop parameter (and the loop may take at
  most the documented extra ``device`` argument).  A field added
  without its loop kwarg - or a renamed kwarg - only fails AT LAUNCH,
  after the run directory and logs exist; this test fails it at
  collection time instead.
"""

from __future__ import annotations

import inspect

import pytest

from configs.config import TrainerConfig
from trainer import build_parser, merge_config
from training.training_loop import training_loop


class TestGradientCheckpointingField:
    def test_defaults_off_and_is_bool_typed(self):
        """Defect risk: the default must be OFF - every pre-existing
        caller (inference smoke runs, the unit suites, small models
        that do not need it) must observe unchanged behaviour; and the
        annotation must be plain ``bool`` so the CLI generator emits a
        boolean-optional flag rather than a value flag."""
        field = TrainerConfig.model_fields["gradient_checkpointing"]
        assert TrainerConfig().gradient_checkpointing is False
        assert field.annotation is bool
        assert field.is_required() is False

    def test_non_boolean_values_are_rejected(self):
        """Failure path: pydantic must reject values that are not
        interpretable as booleans - an ``Any``-typed field would accept
        anything and blow up (or silently misbehave) inside
        ``set_gradient_checkpointing`` deep into the run."""
        with pytest.raises(Exception):
            TrainerConfig(gradient_checkpointing="banana")
        with pytest.raises(Exception):
            TrainerConfig(gradient_checkpointing=[True])


class TestCliFlag:
    def test_boolean_optional_flag_pair_is_generated(self):
        """The auto-generated flag pair: ``--gradient-checkpointing``
        enables, ``--no-gradient-checkpointing`` disables - the same
        shape as every other boolean field of the model."""
        parser = build_parser()
        assert parser.parse_args(
            ["--gradient-checkpointing"]).gradient_checkpointing is True
        assert parser.parse_args(
            ["--no-gradient-checkpointing"]).gradient_checkpointing is False

    def test_unprovided_flag_is_absent_from_the_namespace(self):
        """SUPPRESS semantics: an unprovided flag must be ABSENT, not
        False - that absence is exactly how ``merge_config``
        distinguishes 'operator asked to disable' from 'operator did
        not say anything'.  A leaked False default would silently
        override a config file that enables checkpointing (and vice
        versa) - the classic silent-experiment failure."""
        parser = build_parser()
        args = parser.parse_args([])
        assert "gradient_checkpointing" not in vars(args)

    @pytest.mark.parametrize("file_value,cli,expected", [
        (True, ["--no-gradient-checkpointing"], False),
        (False, ["--gradient-checkpointing"], True),
    ])
    def test_cli_overrides_the_config_file_in_both_directions(
            self, tmp_path, file_value, cli, expected):
        """Precedence: the pilot enables checkpointing in its config
        file; an operator must be able to flip it per invocation
        without editing the file (e.g. to A/B the memory/speed trade),
        and a file that disables it must be overridable too.  Settings
        come from defaults < config file < command line."""
        config = tmp_path / "run.py"
        config.write_text(
            "from configs.config import TrainerConfig\n"
            "def build_config() -> TrainerConfig:\n"
            f"    return TrainerConfig(gradient_checkpointing={file_value})\n")
        from configs.config import load_config
        cfg = load_config(str(config))
        assert cfg.gradient_checkpointing is file_value

        args = build_parser().parse_args(["--config", str(config), *cli])
        merged = merge_config(cfg, args)
        assert merged.gradient_checkpointing is expected

    def test_resolved_config_carries_the_flag_to_the_loop(self):
        """The resolved configuration is handed to ``training_loop``
        field-by-field (``main`` does ``training_loop(**cfg.model_dump())``);
        the flag must survive that translation with its value intact -
        in the default and in the explicitly-set case."""
        assert TrainerConfig().model_dump()["gradient_checkpointing"] \
            is False
        args = build_parser().parse_args(["--gradient-checkpointing"])
        merged = merge_config(TrainerConfig(), args)
        assert merged.model_dump()["gradient_checkpointing"] is True


class TestTrainingLoopSignatureContract:
    def test_every_config_field_is_a_training_loop_parameter(self):
        """THE plumbing contract: ``trainer.main`` passes the whole
        validated config to ``training_loop`` as kwargs.  A field
        without a matching parameter (or a name mismatch - the very
        defect class this change could have introduced by editing only
        one side) raises ``TypeError`` AT LAUNCH TIME, after the output
        directory exists.  Pinned here at collection time instead."""
        loop_params = set(inspect.signature(training_loop).parameters)
        for field in TrainerConfig.model_fields:
            assert field in loop_params, \
                f"TrainerConfig.{field} has no training_loop parameter"

    def test_training_loop_takes_only_the_known_extras(self):
        """The reverse direction: training-loop parameters beyond the
        config model must be exactly the known programmatic-only knobs
        - ``device`` (the explicit device override), ``cfg_dropout`` /
        ``cfg_drop_channels`` (the classifier-free-guidance dropout,
        pre-existing and never exposed on the CLI) - anything ELSE is
        either a config field that lost its model entry (silently
        un-overridable from the CLI) or accidental signature drift."""
        loop_params = set(inspect.signature(training_loop).parameters)
        config_fields = set(TrainerConfig.model_fields)
        assert loop_params - config_fields == \
            {"device", "cfg_dropout", "cfg_drop_channels"}
        assert config_fields <= loop_params
