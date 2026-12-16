"""Tests for scripts/print_all_barra2_variables.py.

The script's entire job is to be the authoritative, machine-consumable
list of valid ``--var-name`` values for the sharded-build entrypoint
(and ``--var`` for the builder).  Defect risks mitigated here:

* **Wrong table printed**: printing the unmapped variables, both lists,
  or a stale table from a *different* checkout (the shared venv's
  editable install points at whichever checkout installed it) would
  hand users variable names that the builder rejects hours... minutes
  into a build, or worse, silently build from a mapping the user is not
  looking at.
* **Non-machine-consumable output**: a header line, trailing blank
  line, extra whitespace or a summary would break
  ``while read -r var`` / ``xargs`` pipelines that build one shard set
  per variable.
* **Silent empty success**: an import failure that printed nothing and
  exited 0 would look exactly like "zero mapped variables"; failures
  must be loud (non-zero exit + traceback naming the module).
* **Install-dependence**: the script must work without the package
  being installed at all (it self-locates its checkout's ``src/``),
  otherwise it breaks in fresh checkouts / other interpreters.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from training_data_builder import variable_mapping

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" \
    / "print_all_barra2_variables.py"


def _run(script_path, *, cwd, extra_flags=(), env=None):
    """Run the script with the test run's own interpreter.

    ``-I -S`` (isolated, no site) hides the shared venv's editable
    install, so the ONLY import source left is the script's own
    self-located ``src/`` - exactly the property under test.
    """
    return subprocess.run(
        [sys.executable, "-I", "-S", *extra_flags, str(script_path)],
        cwd=cwd, capture_output=True, text=True, timeout=120, env=env)


class TestOutputContract:
    def test_output_equals_list_mapped_variables(self):
        """The stdout must be EXACTLY ``list_mapped_variables()``, one
        name per line - not the unmapped list, not both, not a
        reformatted variant.  Run in isolated mode so the script's own
        checkout is provably the import source (see module docstring:
        the venv's editable install points at another checkout)."""
        proc = _run(SCRIPT, cwd=SCRIPT.parents[1])
        assert proc.returncode == 0, proc.stderr
        expected = variable_mapping.list_mapped_variables()
        assert proc.stdout.splitlines() == expected
        # and nothing else: no header, no trailing blank line, no
        # stderr chatter
        assert proc.stdout == "\n".join(expected) + "\n"
        assert proc.stderr == ""

    def test_mapped_not_unmapped_variables(self):
        """The list must be the MAPPED variables: a BARRA2 name with no
        ERA5 counterpart (e.g. 'prra', documented as unconvertible) must
        be absent, while a mapped one ('tas') must be present - printing
        unmapped names would feed the builder variables it rejects."""
        proc = _run(SCRIPT, cwd=SCRIPT.parents[1])
        assert proc.returncode == 0, proc.stderr
        names = set(proc.stdout.split())
        assert "tas" in names
        assert "ta850" in names
        assert names.isdisjoint(set(variable_mapping.list_unmapped_variables()))
        assert "prra" not in names

    def test_nonempty_and_machine_readable(self):
        """Boundary of the line protocol: every line is a bare variable
        name (no blanks, no whitespace padding), the list is non-empty
        and sorted, and the output ends with exactly one newline - so
        ``while read -r v`` loops see no phantom empty variable."""
        proc = _run(SCRIPT, cwd=SCRIPT.parents[1])
        assert proc.returncode == 0, proc.stderr
        lines = proc.stdout.split("\n")
        assert lines[-1] == ""          # single trailing newline
        body = lines[:-1]
        assert body                     # never empty (empty == "nothing mapped")
        assert all(name and name == name.strip() for name in body)
        assert body == sorted(body)
        assert len(body) == len(set(body))

    def test_runs_from_any_cwd(self):
        """cwd-independence: the script self-locates its repository, so
        running it from /tmp (or a user's home) must produce the same
        output as from the repo root - a relative-path import would
        silently print nothing or crash for anyone invoking it by
        absolute path from elsewhere."""
        proc = _run(SCRIPT, cwd="/tmp")
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.splitlines() == \
            variable_mapping.list_mapped_variables()


class TestImportRobustness:
    def test_works_without_the_package_installed(self):
        """The script must not depend on the package being installed
        (editable or otherwise): under ``-I -S`` the venv's site-packages
        and its editable-install .pth are skipped, a bare
        ``import training_data_builder`` fails - yet the script still
        prints the full table via its own ``src/`` insertion."""
        # precondition that gives the test its meaning: in this
        # interpreter the module is ONLY reachable through the
        # editable install (which -I -S hides)
        visible = subprocess.run(
            [sys.executable, "-c", "import training_data_builder"],
            capture_output=True, text=True, timeout=120)
        assert visible.returncode == 0
        hidden = subprocess.run(
            [sys.executable, "-I", "-S", "-c",
             "import training_data_builder"],
            capture_output=True, text=True, timeout=120)
        assert hidden.returncode != 0
        # ... and the script still works
        proc = _run(SCRIPT, cwd="/tmp")
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.splitlines() == \
            variable_mapping.list_mapped_variables()

    def test_missing_src_tree_fails_loudly(self, tmp_path):
        """Failure path: a copy of the script with NO src/ tree next to
        it (e.g. the scripts dir copied alone) must exit non-zero with a
        traceback naming the module - NOT print an empty list and exit
        0, which would read as 'no mapped variables exist'."""
        orphan_dir = tmp_path / "scripts"
        orphan_dir.mkdir()
        orphan = orphan_dir / "print_all_barra2_variables.py"
        orphan.write_text(SCRIPT.read_text())
        proc = _run(orphan, cwd=tmp_path)
        assert proc.returncode != 0
        assert "training_data_builder" in proc.stderr
        assert proc.stdout == ""
