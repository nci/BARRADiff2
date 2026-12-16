"""Trainer configuration package.

:func:`configs.config.load_config` loads a Python config file (which may
live anywhere on the filesystem) and returns a validated
:class:`~configs.config.TrainerConfig`; ``configs.example_config`` is a
documented example of the required ``build_config()`` factory.
"""

from .config import TrainerConfig, load_config

__all__ = ["TrainerConfig", "load_config"]
