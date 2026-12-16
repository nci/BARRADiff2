"""Trainer entrypoint: environment startup, config loading, CLI overrides.

Usage (single process smoke run)::

    python trainer.py --dataset-path /path/to/training_set \\
        --run-dir /path/to/run --total-training-steps 100

Production (multi-node, via ``run_trainer.sh``)::

    torchrun --nnodes=... --nproc_per_node=... trainer.py [options]

Precedence: built-in defaults < config file (``--config PATH``) <
command-line flags.  Every :class:`~configs.config.TrainerConfig` field
is available as a ``--field-name`` flag (underscores become dashes),
so a config file can carry the whole experiment and the CLI can still
override any single setting - the semantics ``run_trainer.sh`` relies
on.
"""

import argparse
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import sys
from pathlib import Path
from typing import Literal, Union, get_args, get_origin

# Make the codebase importable no matter where torchrun starts us.
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs.config import MIXED_PRECISION_CHOICES, TrainerConfig, load_config
from training.training_loop import training_loop


def _field_flags(model_cls):
    """Yield ``(field_name, kwargs)`` argparse flag specs from the model.

    One flag per config field, typed from the field annotation:
    booleans get ``--flag/--no-flag`` optionals, tuples take two values,
    optionals accept the literal ``none`` to mean ``None``.  Every flag
    defaults to "not given" (``SUPPRESS``) so only explicitly-passed
    flags override the config file.
    """
    for name, field in model_cls.model_fields.items():
        annotation = field.annotation
        origin = get_origin(annotation)
        # argparse interpolates '%' in help strings - escape them.
        kwargs = {"help": (field.description or "").replace("%", "%%"),
                  "dest": name}

        if annotation is bool:
            yield name, dict(kwargs, action=argparse.BooleanOptionalAction,
                             default=argparse.SUPPRESS)
            continue
        if origin is tuple:
            inner = get_args(annotation)
            yield name, dict(kwargs, nargs=len(inner),
                             type={float: float, int: int}[inner[0]],
                             default=argparse.SUPPRESS)
            continue
        if origin is Union:  # Optional[...]
            inner = [a for a in get_args(annotation) if a is not type(None)][0]
            if get_origin(inner) is tuple:
                yield name, dict(kwargs, nargs="+", type=float,
                                 default=argparse.SUPPRESS)
                continue
            if inner is int:
                yield name, dict(kwargs, type=_optional(int),
                                 default=argparse.SUPPRESS)
                continue
            if inner is float:
                yield name, dict(kwargs, type=_optional(float),
                                 default=argparse.SUPPRESS)
                continue
            if get_origin(inner) is Literal:
                choices = list(get_args(inner))
                # the literal 'none' is accepted by the choices check and
                # mapped to None in merge_config (argparse checks choices
                # against the CONVERTED value, so the mapping cannot
                # happen in the type converter)
                yield name, dict(kwargs, type=str,
                                 choices=choices + ["none"],
                                 default=argparse.SUPPRESS)
                continue
            yield name, dict(kwargs, type=_optional(str),
                             default=argparse.SUPPRESS)
            continue
        if origin is Literal:
            yield name, dict(kwargs, type=str,
                             choices=list(get_args(annotation)),
                             default=argparse.SUPPRESS)
            continue
        converter = {int: int, float: float, str: str}[annotation]
        yield name, dict(kwargs, type=converter, default=argparse.SUPPRESS)


def _optional(inner_type):
    """A converter accepting ``none`` (case-insensitive) as ``None``."""
    def convert(value):
        if isinstance(value, str) and value.strip().lower() == "none":
            return None
        return inner_type(value)
    convert.__name__ = f"optional_{inner_type.__name__}"
    return convert


def build_parser():
    parser = argparse.ArgumentParser(
        prog="trainer.py",
        description="Train the two-stream DiT rectified-flow downscaler "
                    "(see run_trainer.sh for the distributed launcher).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        fromfile_prefix_chars="@",
    )
    parser.add_argument(
        "--config", metavar="PATH", default=None,
        help="Python config file providing a build_config() -> TrainerConfig "
             "factory; CLI flags override its settings")
    group = parser.add_argument_group(
        "configuration",
        "every TrainerConfig field (defaults shown); overrides --config")
    for name, kwargs in _field_flags(TrainerConfig):
        flag = "--" + name.replace("_", "-")
        group.add_argument(flag, **kwargs)
    return parser


def _pin_cpu_threads() -> None:
    """PBS sessions export OMP_NUM_THREADS=1, which makes torch CPU
    convolutions crawl; pin the thread count to the session's core
    allowance unless the caller chose one."""
    if "PBS_NCPUS" in os.environ and os.environ.get("OMP_NUM_THREADS", "1") == "1":
        os.environ["OMP_NUM_THREADS"] = os.environ["PBS_NCPUS"]


def merge_config(cfg: TrainerConfig, args) -> TrainerConfig:
    """Merge explicitly-provided CLI arguments into a config.

    Only arguments the user actually passed reach the merge (the parser
    suppresses unprovided flags); the literal ``none`` maps to ``None``
    for optional fields so ``--lr-decay-steps none`` can reset the
    config-file's value.  The merged result is re-validated by the
    pydantic model, so a type-incompatible override fails here.
    """
    overrides = {}
    for key, value in vars(args).items():
        if key == "config":
            continue
        if isinstance(value, str) and value.strip().lower() == "none":
            annotation = TrainerConfig.model_fields[key].annotation
            if get_origin(annotation) is Union and \
                    type(None) in get_args(annotation):
                value = None
        overrides[key] = value
    return TrainerConfig(**{**cfg.model_dump(), **overrides})


def main(argv=None):
    _pin_cpu_threads()

    parser = build_parser()
    args = parser.parse_args(argv)

    # defaults < config file < CLI
    if args.config:
        cfg = load_config(args.config)
    else:
        cfg = TrainerConfig()
    cfg = merge_config(cfg, args)
    cfg.validate_schedule()

    if os.environ.get("RANK", "0") == "0":
        print("resolved trainer configuration:")
        print(cfg.model_dump_json(indent=2))

    training_loop(**cfg.model_dump())


if __name__ == "__main__":
    main()
