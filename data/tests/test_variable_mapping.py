"""Tests for the variable mapping / unit-conversion integration.

Defect risks mitigated here:

* ``get_c2_training_pair_templates`` drifting from
  ``variable_mapping.VARIABLE_MAPPING`` (the single source of truth): a
  template whose variable pair is missing from the mapping would raise a
  confusing ``KeyError`` deep inside a ray worker hours into a build
  instead of at construction time.
* Wrong unit-conversion constants silently rescaling entire channels of
  the training set (e.g. forgetting the 1000/3600 water-density factor
  leaves a ~3600x gap between ERA5 ``tp`` and BARRA2 ``pr``).
* The unit-conversion lookup being keyed the wrong way round
  (BARRA2-name keyed here, ERA5-name keyed in the retired template
  logic): ``zg500`` must resolve to 1/g, but a lookup by the ERA5 name
  ``z`` would resolve to a *different* record.
"""

from __future__ import annotations

import pytest

from training_data_builder import variable_mapping
from training_data_builder.training_data import (
    get_c2_training_pair_templates,
    get_unit_conversion_coefficient,
)

STANDARD_GRAVITY = 9.80665


class TestTemplateConstruction:
    """get_c2_training_pair_templates must mirror the mapping table 1:1."""

    def test_every_mapped_variable_has_exactly_one_template(self):
        """Defect risk: a dropped/duplicated template silently drops or
        double-builds a variable's training set."""
        templates = get_c2_training_pair_templates()
        barra2_vars = [t[-1].split("/")[-1].split("_")[0] for t in templates]
        assert sorted(barra2_vars) == variable_mapping.list_mapped_variables()
        assert len(barra2_vars) == len(set(barra2_vars))

    def test_template_fields_match_the_mapping_records(self):
        """Each template's ERA5 name/level must equal the mapping record
        for its BARRA2 variable - otherwise get_training_sample would
        load the wrong ERA5 file for a correctly-named BARRA target."""
        mapping = variable_mapping.VARIABLE_MAPPING
        for inp_tpl, level, tgt_tpl in get_c2_training_pair_templates():
            barra2_var = tgt_tpl.split("/")[-1].split("_")[0]
            rec = mapping[barra2_var]
            era5_var = inp_tpl.split("/")[-1].split("_")[0]
            assert era5_var == rec["era5_var"]
            assert level == rec["era5_level"]

    def test_templates_are_deterministic(self):
        """Defect risk: non-deterministic ordering makes shard-seeded
        builds and resume-from-checkpoint address the wrong templates."""
        assert get_c2_training_pair_templates() == get_c2_training_pair_templates()

    def test_path_placeholders_and_roots(self):
        """The path templates must keep the exact directory conventions
        of the real datasets (monthly spans, 'latest' dirs, file naming)
        - a malformed placeholder fails loudly at .format() time, but a
        wrong *convention* only fails when a worker tries to open the
        file."""
        for inp_tpl, level, tgt_tpl in get_c2_training_pair_templates():
            assert "{era5_year}" in inp_tpl and "{era5_ts}" in inp_tpl
            assert "{barra_ts}" in tgt_tpl
            assert "/latest/" in tgt_tpl
            assert "_AUST-04_ERA5_historical_hres_BOM_BARRA-C2_v1_1hr_" in tgt_tpl
            if level is None:
                assert "_era5_oper_sfc_" in inp_tpl
                assert "single-levels/reanalysis" in inp_tpl
            else:
                assert "_era5_oper_pl_" in inp_tpl
                assert "pressure-levels/reanalysis" in inp_tpl
                # the pressure level is baked into the BARRA2 variable
                # name (e.g. ta850; hus1000 has no separator, so test
                # membership of the digits, not '_<level>')
                barra2_var = tgt_tpl.split("/")[-1].split("_")[0]
                assert barra2_var.endswith(str(level))

    def test_unmapped_variables_are_excluded(self):
        """BARRA2 variables documented as having no ERA5 counterpart
        (e.g. prra: hourly maximum vs ERA5's hourly mean) must NOT get a
        template - their training pairs would be physically meaningless."""
        templates = get_c2_training_pair_templates()
        barra2_vars = {t[-1].split("/")[-1].split("_")[0] for t in templates}
        for unmapped in ("prra", "mrsos", "hurs", "maxcolrefl"):
            assert unmapped not in barra2_vars
            assert unmapped in variable_mapping.UNMAPPED_BARRA2_VARIABLES

    def test_surface_and_pressure_level_variables_present(self):
        """Both path kinds (single-level and pressure-level) must be
        produced; the original template hard-coded exactly these
        canonical examples."""
        templates = get_c2_training_pair_templates()
        barra2_vars = {t[-1].split("/")[-1].split("_")[0] for t in templates}
        assert {"tas", "uas", "vas", "ps", "psl", "prw", "pr", "clt",
                "rlds", "rldscs", "CAPE"} <= barra2_vars
        assert {f"ta{lv}" for lv in (200, 500, 700, 850)} <= barra2_vars
        assert {f"zg{lv}" for lv in (200, 500, 700, 850)} <= barra2_vars


class TestUnitConversionCoefficients:
    """The conversion constants are analytic oracles from unit algebra."""

    @pytest.mark.parametrize("barra2_var, expected", [
        ("tas", 1.0),          # K -> K
        ("uas", 1.0),          # m s-1 -> m s-1
        ("ps", 1.0),           # Pa -> Pa
        ("pr", 1000.0 / 3600.0),        # m of water per hour -> kg m-2 s-1
        ("prsn", 1000.0 / 3600.0),
        ("evspsbl", -1000.0 / 3600.0),  # + ECMWF's downward-positive flip
        ("clt", 100.0),        # fraction (0-1) -> percent
        ("rlds", 1.0 / 3600.0),         # J m-2 per hour -> W m-2
        ("rldscs", 1.0 / 3600.0),
        ("rlut", -1.0 / 3600.0),        # + upward-positive flip
        ("hfls", -1.0 / 3600.0),
        ("zg500", 1.0 / STANDARD_GRAVITY),  # geopotential -> height
        ("ta850", 1.0),
        ("hus700", 1.0),
        ("wap200", 1.0),
        ("CAPE", 1.0),         # same units (documented model bias, not unit gap)
    ])
    def test_known_coefficients(self, barra2_var, expected):
        """Each constant follows from dimensional analysis of the two
        datasets' units attributes (see variable_mapping.py docstrings
        for the empirical verification); a wrong constant rescales a
        whole channel of the training set."""
        assert get_unit_conversion_coefficient(barra2_var) == pytest.approx(expected)

    def test_lookup_is_barra2_name_keyed(self):
        """The retired template keyed conversions by the ERA5 name; the
        replacement is keyed by the BARRA2 name.  For 'z' vs 'zg500' the
        distinction is load-bearing: the *level-suffixed* name is what
        tgt_vars/build args use."""
        assert get_unit_conversion_coefficient("zg500") == pytest.approx(
            1.0 / STANDARD_GRAVITY)
        with pytest.raises(KeyError):
            get_unit_conversion_coefficient("z")

    def test_unmapped_variable_raises_with_reason(self):
        """A documented-unmapped variable must fail with the documented
        reason (not a bare KeyError) so a mis-configured build variable
        is diagnosable from the log alone."""
        with pytest.raises(KeyError, match="hourly MAXIMUM"):
            get_unit_conversion_coefficient("prra")

    def test_unknown_variable_raises(self):
        """Typos in --var must fail loudly, never silently build data."""
        with pytest.raises(KeyError, match="Unknown variable name"):
            get_unit_conversion_coefficient("not_a_var")

    def test_every_template_resolves_a_coefficient(self):
        """The import-time guard's contract: no template may exist
        without a coefficient (otherwise the build fails per-sample in a
        ray worker instead of at startup)."""
        for inp_tpl, level, tgt_tpl in get_c2_training_pair_templates():
            barra2_var = tgt_tpl.split("/")[-1].split("_")[0]
            c = get_unit_conversion_coefficient(barra2_var)
            assert isinstance(c, float) and c != 0.0
