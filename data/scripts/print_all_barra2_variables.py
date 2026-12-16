#!/usr/bin/env python
"""Print every BARRA-C2 variable that maps to an ERA5 counterpart.

Prints ``training_data_builder.variable_mapping.list_mapped_variables()``
- the single source of truth for the ERA5<->BARRA2 equivalence table -
to stdout, one variable name per line, no header (machine-consumable:

    scripts/print_all_barra2_variables.py
    scripts/print_all_barra2_variables.py | grep ta
    scripts/print_all_barra2_variables.py | while read -r v; do ...; done

Use the output to pick valid ``--var-name`` values for
``scripts/run_build_sharded_training_set.sh`` and ``--var`` values for
``training_data_builder.build_training_set``: a name NOT in this list
either has no ERA5 counterpart (see
``UNMAPPED_BARRA2_VARIABLES`` for the documented reason) or is not a
BARRA2 variable name at all.

The script works from any cwd and does NOT require the package to be
installed: it locates its own repository and puts ``src/`` at the FRONT
of ``sys.path``, so the variable mapping always comes from THIS
checkout.  (Without that, the shared venv's editable install - which
points at whatever checkout installed it - would silently win with a
possibly different table.)
"""

from __future__ import annotations

import sys
from pathlib import Path


def _repo_src() -> Path:
    """Absolute path of this checkout's src/ directory."""
    return Path(__file__).resolve().parents[1] / "src"


def main() -> int:
    src = str(_repo_src())
    if src not in sys.path:
        # front of the list: THIS checkout's mapping table must win
        # over any installed (editable or not) copy
        sys.path.insert(0, src)

    from training_data_builder.variable_mapping import list_mapped_variables

    for name in list_mapped_variables():
        print(name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
