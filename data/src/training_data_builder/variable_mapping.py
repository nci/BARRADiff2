"""ERA5 <-> BARRA2 (BARRA-C2, AUST-04, 1-hourly) climate variable mapping.

This module provides the lookup tables that map every BARRA2 variable
(product ``BARRA-C2``, domain ``AUST-04``, frequency ``1hr``) to its
equivalent variable in the ERA5 reanalysis hosted at /g/data/rt52/era5,
together with the scalar unit-conversion coefficient ``c`` such that

    <BARRA2 value>  ==  <ERA5 value> * c            (numerically close)

Mapping equivalence means one of
  1. the two variables represent the same physical field (same CF standard
     name / same quantity at the same level), or
  2. the two variables are "duals": the same physical quantity expressed in
     different measurement units, so that a single multiplicative
     coefficient converts one into the other (e.g. ERA5 total precipitation
     ``tp`` is an hourly accumulation in metres of water, while BARRA2 ``pr``
     is a precipitation flux in kg m-2 s-1; c = 1000 / 3600).

All mappings and coefficients below were verified empirically against real
files (June 2020 patches, monthly domain statistics; see
``scripts/verify_mappings_stats.py`` and ``scripts/stats_evidence.json``):

  * ERA5-internal cross-checks confirm every conversion factor exactly, e.g.
    ``tp * 1000/3600 == mtpr`` (ERA5's own rate product) to ~1e-5 relative,
    ``strd / 3600 == msdwlwrf``, ``z / 9.80665`` reproduces geopotential
    height (zg500 mean 5759.6 m vs 56502.7 m2/s2 * c, rel. err 4e-4).
  * Cross-dataset monthly means/medians agree to ~0.02-0.3 relative for
    most fields; precipitation/cloud/CAPE/runoff-type fields are looser
    (documented per mapping) because the two reanalyses are different models.

Typical usage::

    from variable_mapping import (
        get_variable_mapping, get_unit_conversion_coefficient)

    era5_var, era5_level, barra2_var = get_variable_mapping("pr")
    # -> ("tp", None, "pr")
    c = get_unit_conversion_coefficient("pr")     # -> 0.2777... == 1000/3600
    barra2_flux = era5_tp_values * c

    get_variable_mapping("ta850")
    # -> ("t", 850, "ta850")      # ERA5 pressure-level temperature at 850 hPa
    get_unit_conversion_coefficient("zg500")       # -> 1/9.80665

    get_variable_mapping("BWD03")
    # -> raises KeyError (BARRA2-only severe-weather diagnostic; see
    #    UNMAPPED_BARRA2_VARIABLES for the documented reason)
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Tuple

__all__ = [
    "BARRA2_1HR_ROOT",
    "ERA5_PRESSURE_LEVELS_ROOT",
    "ERA5_SINGLE_LEVELS_ROOT",
    "ERA5_NETCDF_VARIABLE_NAMES",
    "BARRA2_PRESSURE_LEVELS",
    "STANDARD_GRAVITY",
    "VARIABLE_MAPPING",
    "CONVERSION_LOOKUP",
    "UNMAPPED_BARRA2_VARIABLES",
    "get_variable_mapping",
    "get_unit_conversion_coefficient",
    "is_mapped",
    "list_mapped_variables",
    "list_unmapped_variables",
    "iter_mappings",
]

# ---------------------------------------------------------------------------
# Dataset locations (NCI /g/data paths)
# ---------------------------------------------------------------------------

BARRA2_1HR_ROOT = (
    "/g/data/ob53/BARRA2/output/reanalysis/AUST-04/BOM/ERA5/historical/"
    "hres/BARRA-C2/v1/1hr"
)
ERA5_SINGLE_LEVELS_ROOT = "/g/data/rt52/era5/single-levels/reanalysis"
ERA5_PRESSURE_LEVELS_ROOT = "/g/data/rt52/era5/pressure-levels/reanalysis"

# Some ERA5 netCDF files store the data variable under a different name than
# the directory / CDS short name (gotcha when opening files programmatically).
ERA5_NETCDF_VARIABLE_NAMES: Dict[str, str] = {
    "2t": "t2m",
    "2d": "d2m",
    "10u": "u10",
    "10v": "v10",
    "100u": "u100",
    "100v": "v100",
    "10fg": "fg10",
}

# The 14 pressure levels (hPa) at which BARRA2 provides level fields.
BARRA2_PRESSURE_LEVELS: Tuple[int, ...] = (
    200, 300, 400, 500, 600, 700, 750, 800, 850, 900, 925, 950, 975, 1000,
)

# WMO standard gravity used by ECMWF to relate geopotential (m2 s-2) to
# geopotential height (m):  height = geopotential / g.
STANDARD_GRAVITY = 9.80665

# Unit-conversion factors.
_WATER_DENSITY = 1000.0          # kg per m3 of liquid water
_SECONDS_PER_HOUR = 3600.0
_M_TO_FLUX = _WATER_DENSITY / _SECONDS_PER_HOUR      # m/hour -> kg m-2 s-1
_J_TO_W = 1.0 / _SECONDS_PER_HOUR                    # J m-2/hour -> W m-2


# ---------------------------------------------------------------------------
# Mapped variables
# ---------------------------------------------------------------------------
# Keyed by BARRA2 variable name. Each record carries:
#   era5_var                ERA5 short name (== directory name under rt52)
#   era5_level              pressure level in hPa, or None for surface fields
#   conversion_coefficient  scalar c with <BARRA2> == <ERA5> * c
#   justification           why the mapping is an equivalence (metadata +
#                          empirical evidence)
#
# Sign conventions (verified empirically, June 2020):
#   * ERA5 water/energy fluxes are positive DOWNWARD (e: evaporation is
#     negative, slhf/sshf negative when the surface loses energy, ttr
#     negative for outgoing longwave). BARRA2 hfls/hfss/evspsbl/rlut are
#     positive UPWARD -> their coefficients are negative.
#   * ERA5 cloud fractions are 0-1; BARRA2 clt/clh/clm/cll are percent -> x100.
#   * ERA5 zg-source 'z' is geopotential (m2 s-2); BARRA2 zg is height (m)
#     -> divide by standard gravity.
VARIABLE_MAPPING: Dict[str, Dict] = {}


def _add(barra2: str, era5: str, level: Optional[int], coeff: float,
         why: str) -> None:
    VARIABLE_MAPPING[barra2] = {
        "era5_var": era5,
        "era5_level": level,
        "conversion_coefficient": float(coeff),
        "justification": why,
    }


# ----- near-surface / surface fields (identical physical fields & units) ----
_add("tas", "2t", None, 1.0,
     "Screen-level air temperature: BARRA2 tas 'Near-Surface Air Temperature' "
     "(K, height 1.5 m) vs ERA5 2t '2 metre temperature' (K). Same field; the "
     "1.5 m vs 2 m height difference is negligible. June 2020 domain means "
     "291.72 vs 291.67 K (rel. 2e-4).")
_add("tasmax", "mx2t", None, 1.0,
     "Hourly maximum screen temperature: BARRA2 tasmax (cell_methods "
     "'time: maximum over 1 hour') vs ERA5 mx2t 'Maximum temperature at 2 "
     "metres since previous post-processing' (hourly max over the past "
     "hour). Same field and sampling definition (K).")
_add("tasmin", "mn2t", None, 1.0,
     "Hourly minimum screen temperature: BARRA2 tasmin vs ERA5 mn2t "
     "'Minimum temperature at 2 metres since previous post-processing'. "
     "Same field and sampling definition (K).")
_add("tasmean", "2t", None, 1.0,
     "Hourly mean screen temperature: BARRA2 tasmean (cell_methods 'time: "
     "mean over 1H') is the time-averaged form of the same 2 m temperature "
     "field that ERA5 provides instantaneously as 2t; monthly statistics of "
     "an hourly mean and hourly instantaneous series are equivalent to first "
     "order (June 2020 means 291.72 vs 291.67 K).")
_add("ts", "skt", None, 1.0,
     "Surface (skin) temperature: BARRA2 ts 'Surface Temperature' "
     "(standard_name surface_temperature, K) vs ERA5 skt 'Skin temperature' "
     "(K). Same field.")
_add("tsmean", "skt", None, 1.0,
     "Hourly mean surface temperature: time-averaged form of BARRA2 ts; ERA5 "
     "skt is the same skin-temperature field sampled instantaneously.")
_add("uas", "10u", None, 1.0,
     "Eastward near-surface wind: BARRA2 uas (scalar height coordinate = "
     "10 m) vs ERA5 10u '10 metre U wind component' (m s-1). Same field at "
     "the same height.")
_add("vas", "10v", None, 1.0,
     "Northward near-surface wind: BARRA2 vas (height 10 m) vs ERA5 10v "
     "'10 metre V wind component' (m s-1). Same field at the same height.")
_add("uasmean", "10u", None, 1.0,
     "Hourly mean eastward 10 m wind: time-averaged form of BARRA2 uas; "
     "ERA5 10u is the same field sampled instantaneously (June 2020 means "
     "-1.38 vs -1.23 m s-1).")
_add("vasmean", "10v", None, 1.0,
     "Hourly mean northward 10 m wind: time-averaged form of BARRA2 vas; "
     "ERA5 10v is the same field sampled instantaneously.")
_add("ua100m", "100u", None, 1.0,
     "100 m eastward wind: BARRA2 ua100m (height 100 m) vs ERA5 100u '100 "
     "metre U wind component' (m s-1). Same field at the same height.")
_add("va100m", "100v", None, 1.0,
     "100 m northward wind: BARRA2 va100m (height 100 m) vs ERA5 100v "
     "'100 metre V wind component' (m s-1). Same field at the same height.")
_add("sfcWind", "wind", None, 1.0,
     "Near-surface wind speed: BARRA2 sfcWind 'Near-Surface Wind Speed' "
     "(wind_speed, height 10 m, m s-1) vs ERA5 wind '10 metre wind speed' "
     "(m s-1). Same physical field and units. CAVEAT: the ERA5 product comes "
     "from the wave model stream (0.5 deg grid) and is defined over ocean "
     "points only (land is fill); over land derive wind speed as "
     "sqrt(10u**2 + 10v**2). Ocean-point June 2020 means: 7.46 (BARRA2) vs "
     "8.01 m s-1 (ERA5), rel. 0.07.")
_add("wsgs", "i10fg", None, 1.0,
     "Instantaneous 10 m wind gust: BARRA2 wsgs 'Near-Surface Wind Speed of "
     "Gust' vs ERA5 i10fg 'Instantaneous 10 metre wind gust' (m s-1). Same "
     "field (June 2020 means 8.99 vs 9.20 m s-1).")
_add("wsgsmax", "10fg", None, 1.0,
     "Hourly maximum 10 m wind gust: BARRA2 wsgsmax (cell_methods 'time: "
     "maximum over 1 hour') vs ERA5 10fg 'Wind speed of gust since previous "
     "post-processing' (internal netCDF name fg10) - the gust maximum over "
     "the past post-processing hour (m s-1). Same field (June 2020 means "
     "9.59 vs 9.42 m s-1).")
_add("ps", "sp", None, 1.0,
     "Surface air pressure: BARRA2 ps (standard_name surface_air_pressure, "
     "Pa) vs ERA5 sp 'Surface pressure' (Pa). Same field (June 2020 means "
     "100469 vs 100497 Pa, rel. 3e-4).")
_add("psl", "msl", None, 1.0,
     "Sea-level pressure: BARRA2 psl (air_pressure_at_mean_sea_level, Pa) vs "
     "ERA5 msl 'Mean sea level pressure' (Pa). Same field (rel. 3e-4).")
_add("prw", "tcwv", None, 1.0,
     "Column water vapour: BARRA2 prw 'Water Vapor Path' "
     "(atmosphere_mass_content_of_water_vapor, kg m-2) vs ERA5 tcwv 'Total "
     "column water vapour' (kg m-2). Same field (June 2020 means 23.79 vs "
     "22.68 kg m-2, rel. 0.05).")
_add("clivi", "tciw", None, 1.0,
     "Column cloud ice: BARRA2 clivi 'Ice Water Path' "
     "(atmosphere_mass_content_of_cloud_ice, kg m-2) vs ERA5 tciw 'Total "
     "column cloud ice water' (kg m-2). Same field; NOTE the two models "
     "differ strongly in amount (June 2020 means 0.082 vs 0.013 kg m-2 - "
     "ERA5 is known for a low ice-water path) - a model difference, not a "
     "unit difference (both kg m-2).")
_add("clwvi", "tclw", None, 1.0,
     "Column condensed water: BARRA2 clwvi 'Condensed Water Path' "
     "(atmosphere_mass_content_of_cloud_condensed_water, kg m-2). ERA5 has "
     "no combined liquid+ice product; the closest single variable is tclw "
     "'Total column cloud liquid water' (kg m-2). Evidence: BARRA2 mean "
     "0.063 kg m-2 sits between ERA5 tclw (0.047) and tclw+tciw (0.060); "
     "pointwise correlations slightly favour tclw (0.33 vs 0.31). The ice "
     "part is separately available as clivi->tciw. Same units, coefficient "
     "1.0; expect BARRA2 to read ~30% above tclw.")
_add("zmla", "blh", None, 1.0,
     "Boundary-layer depth: BARRA2 zmla 'Height of Boundary Layer' "
     "(atmosphere_boundary_layer_thickness, m) vs ERA5 blh 'Boundary layer "
     "height' (m). Same field; boundary-layer depth is strongly "
     "model-dependent (June 2020 means 638 vs 779 m, rel. 0.22).")
_add("CAPE", "cape", None, 1.0,
     "Convective available potential energy: BARRA2 CAPE (wrt surface "
     "parcel, J kg-1) vs ERA5 cape 'Convective available potential energy' "
     "(J kg-1). Same field; NOTE the models' parcel/lift formulations "
     "differ strongly (June 2020 means 253 vs 50 J kg-1) - a model "
     "difference, not a unit difference.")
_add("CIN", "cin", None, 1.0,
     "Convective inhibition: BARRA2 CIN (wrt surface parcel, J kg-1, "
     "positive) vs ERA5 cin 'Convective inhibition' (J kg-1, positive). "
     "Same field. CAVEAT: the rt52 ERA5 cin files are packed such that CIN < "
     "~0.008 J kg-1 is stored as the fill value (and CIN > ~1000 is "
     "clipped); treat fill as 0 for statistics (June 2020 means after "
     "restoring zeros: 13.5 vs 16.0 J kg-1, rel. 0.19).")
_add("prmax", "mxtpr", None, 1.0,
     "Hourly maximum precipitation rate: BARRA2 prmax 'Hourly Maximum "
     "Precipitation Rate' (precipitation_flux, kg m-2 s-1) vs ERA5 mxtpr "
     "'Maximum total precipitation rate since previous post-processing' "
     "(kg m-2 s-1). Same field and units; NOTE the mean of hourly maxima is "
     "resolution-sensitive - BARRA2 4 km peaks average ~2.5x the smoothed "
     "ERA5 0.25 deg maxima (June 2020 means 1.01e-4 vs 4.1e-5 kg m-2 s-1). "
     "Coefficient stays 1.0 (identical units); the gap is physical.")

# ----- cloud fractions: ERA5 reports 0-1 fractions, BARRA2 percent ----
_add("clt", "tcc", None, 100.0,
     "Total cloud cover: BARRA2 clt (cloud_area_fraction, units '%') vs "
     "ERA5 tcc 'Total cloud cover' (units '0-1' fraction). Same field; unit "
     "conversion percent = fraction x 100 (June 2020 means 54.0% vs "
     "0.489x100).")
_add("clh", "hcc", None, 100.0,
     "High-cloud cover: BARRA2 clh (%, cloud_area_fraction_in_atmosphere_"
     "layer) vs ERA5 hcc 'High cloud cover' (0-1). Same field, x100 unit "
     "conversion (June 2020 means 20.7% vs 0.266x100).")
_add("clm", "mcc", None, 100.0,
     "Mid-cloud cover: BARRA2 clm (%) vs ERA5 mcc 'Medium cloud cover' "
     "(0-1). Same field, x100 unit conversion (June 2020 means 19.7% vs "
     "0.181x100).")
_add("cll", "lcc", None, 100.0,
     "Low-cloud cover: BARRA2 cll (%) vs ERA5 lcc 'Low cloud cover' (0-1). "
     "Same field, x100 unit conversion; low cloud is the most model-"
     "sensitive of the layers (June 2020 means 35.8% vs 0.259x100).")

# ----- water-depth accumulations (ERA5 m of water equivalent per hour)
#       vs BARRA2 mass fluxes (kg m-2 s-1): c = 1000 kg/m3 / 3600 s ----
_add("pr", "tp", None, _M_TO_FLUX,
     "Total precipitation: BARRA2 pr (precipitation_flux, kg m-2 s-1, mean "
     "over each hour) vs ERA5 tp 'Total precipitation' (m of water "
     "equivalent accumulated over the past hour). Duals: 1 m of water over "
     "1 h == 1000 kg m-2 / 3600 s, i.e. c = 1000/3600 = 0.27778. Verified: "
     "ERA5's own rate product satisfies tp x 1000/3600 == mtpr to 3e-5 "
     "relative; June 2020 domain means: 3.82e-5 vs 9.50e-5 x 0.27778 = "
     "2.64e-5 kg m-2 s-1 (BARRA2 ~30% wetter - a known downscaled-"
     "orographic-precipitation enhancement, not a unit error).")
_add("prsn", "sf", None, _M_TO_FLUX,
     "Snowfall: BARRA2 prsn (snowfall_flux, kg m-2 s-1) vs ERA5 sf "
     "'Snowfall' (m of water equivalent accumulated over the past hour). "
     "Duals with c = 1000/3600; verified via ERA5's own rate product "
     "(sf x 1000/3600 == msr to 4e-5). Snow is near-zero over most of "
     "Australia in any month, so statistics need absolute floors.")
_add("evspsbl", "e", None, -_M_TO_FLUX,
     "Evapotranspiration: BARRA2 evspsbl (water_evapotranspiration_flux, "
     "kg m-2 s-1, positive upward) vs ERA5 e 'Evaporation' (m of water "
     "equivalent per hour, ECMWF convention positive DOWNWARD, i.e. "
     "evaporation is negative). Duals with c = -1000/3600 (sign flip + "
     "unit change). Verified: e x 1000/3600 == mer (ERA5's own rate "
     "product) to 2e-6; June 2020 means 4.03e-5 vs -1.44e-4 x (-0.27778) = "
     "4.00e-5 kg m-2 s-1 (rel. 0.009).")
_add("evspsblpot", "pev", None, -_M_TO_FLUX,
     "Potential evapotranspiration: BARRA2 evspsblpot "
     "(water_potential_evaporation_flux, kg m-2 s-1, positive upward) vs "
     "ERA5 pev 'Potential evaporation' (m of water equivalent per hour, "
     "positive downward, near zero at night). Duals with c = -1000/3600; "
     "verified via ERA5's own rate product (pev x 1000/3600 == mper). NOTE "
     "the formulations differ (JULES Penman-Monteith vs HTESSEL "
     "aerodynamic): June 2020 means differ by ~7x, so this mapping fixes "
     "field identity and units, not magnitudes.")
_add("mrro", "ro", None, _M_TO_FLUX,
     "Total runoff: BARRA2 mrro (runoff_flux, kg m-2 s-1) vs ERA5 ro "
     "'Runoff' (m of water equivalent accumulated over the past hour; "
     "surface + sub-surface, verified ro == sro + ssro to 1e-3). Duals with "
     "c = 1000/3600; verified via mror == ro x 1000/3600 to 2e-4. Runoff "
     "partitioning differs strongly between land schemes (June 2020 means "
     "1.02e-5 vs 2.33e-6 kg m-2 s-1).")
_add("mrros", "sro", None, _M_TO_FLUX,
     "Surface runoff: BARRA2 mrros (surface_runoff_flux, kg m-2 s-1) vs "
     "ERA5 sro 'Surface runoff' (m per hour). Duals with c = 1000/3600; "
     "verified via msror == sro x 1000/3600 to 2e-3. Same land-scheme "
     "caveat as mrro.")

# ----- radiative / heat-flux accumulations (ERA5 J m-2 per hour)
#       vs BARRA2 mean fluxes (W m-2): c = 1/3600 (and sign flips
#       wherever BARRA2 uses positive-up) ----
_add("rlds", "strd", None, _J_TO_W,
     "Surface downwelling longwave: BARRA2 rlds "
     "(surface_downwelling_longwave_flux_in_air, W m-2, hourly mean) vs "
     "ERA5 strd 'Surface thermal radiation downwards' (J m-2 accumulated "
     "over the past hour). Duals with c = 1/3600; verified via ERA5's own "
     "flux product (strd/3600 == msdwlwrf exactly). June 2020 means 354.5 "
     "vs 345.96 W m-2 (rel. 0.024).")
_add("rldscs", "strdc", None, _J_TO_W,
     "Clear-sky surface downwelling longwave: BARRA2 rldscs vs ERA5 strdc "
     "'Surface thermal radiation downward clear-sky' (J m-2 per hour); "
     "c = 1/3600; verified strdc/3600 == msdwlwrfcs. June 2020 means 330.2 "
     "vs 326.9 W m-2 (rel. 0.01).")
_add("rsds", "ssrd", None, _J_TO_W,
     "Surface downwelling shortwave: BARRA2 rsds "
     "(surface_downwelling_shortwave_flux_in_air, W m-2, hourly mean) vs "
     "ERA5 ssrd 'Surface solar radiation downwards' (J m-2 per hour). "
     "Duals with c = 1/3600; verified ssrd/3600 == msdwswrf. June 2020 "
     "means 126.2 vs 137.4 W m-2 (rel. 0.09 - cloud differences).")
_add("rsdscs", "ssrdc", None, _J_TO_W,
     "Clear-sky surface downwelling shortwave: BARRA2 rsdscs vs ERA5 ssrdc "
     "'Surface solar radiation downward clear-sky' (J m-2 per hour); "
     "c = 1/3600; verified ssrdc/3600 == msdwswrfcs. June 2020 means 173.1 "
     "vs 167.0 W m-2 (rel. 0.035).")
_add("rsdsdir", "fdir", None, _J_TO_W,
     "Surface direct downwelling shortwave: BARRA2 rsdsdir "
     "(surface_direct_downwelling_shortwave_flux_in_air, W m-2) vs ERA5 "
     "fdir 'Total sky direct solar radiation at surface' (J m-2 per hour). "
     "Duals with c = 1/3600; verified fdir/3600 == msdrswrf. Direct-beam "
     "radiation is the most cloud/aerosol-sensitive flux (June 2020 means "
     "81.7 vs 97.0 W m-2).")
_add("rsdt", "tisr", None, _J_TO_W,
     "TOA incident shortwave: BARRA2 rsdt (toa_incoming_shortwave_flux, "
     "W m-2) vs ERA5 tisr 'TOA incident solar radiation' (J m-2 per hour). "
     "Duals with c = 1/3600; verified tisr/3600 == mtdwswrf. This is pure "
     "astronomy, so the datasets agree almost exactly (June 2020 means "
     "244.6 vs 243.0 W m-2, rel. 0.006).")
_add("rlut", "ttr", None, -_J_TO_W,
     "TOA outgoing longwave: BARRA2 rlut (toa_outgoing_longwave_flux, "
     "W m-2, positive upward) vs ERA5 ttr 'Top net thermal radiation' "
     "(J m-2 per hour, ECMWF convention positive DOWNWARD, i.e. negative "
     "for outgoing). Duals with c = -1/3600 (sign flip + unit change); "
     "verified ttr/3600 == mtnlwrf and cross-checked -mtnlwrf == rlut "
     "(June 2020 means 254.1 vs -936418 x (-1/3600) = 260.1 W m-2, "
     "rel. 0.024).")
_add("rlutcs", "ttrc", None, -_J_TO_W,
     "Clear-sky TOA outgoing longwave: BARRA2 rlutcs vs ERA5 ttrc 'Top net "
     "thermal radiation, clear sky' (J m-2 per hour, positive down). "
     "c = -1/3600; verified ttrc/3600 == mtnlwrfcs. June 2020 means 274.4 "
     "vs 276.9 W m-2 (rel. 0.009).")
_add("hfls", "slhf", None, -_J_TO_W,
     "Surface upward latent heat flux: BARRA2 hfls "
     "(surface_upward_latent_heat_flux, W m-2, positive upward) vs ERA5 "
     "slhf 'Surface latent heat flux' (J m-2 per hour, positive downward - "
     "evaporation is negative). Duals with c = -1/3600; verified slhf/3600 "
     "== mslhf. June 2020 means 100.9 vs -359882 x (-1/3600) = 99.97 W m-2 "
     "(rel. 0.009).")
_add("hfss", "sshf", None, -_J_TO_W,
     "Surface upward sensible heat flux: BARRA2 hfss "
     "(surface_upward_sensible_heat_flux, W m-2, positive upward) vs ERA5 "
     "sshf 'Surface sensible heat flux' (J m-2 per hour, positive "
     "downward). Duals with c = -1/3600; verified sshf/3600 == msshf. "
     "Winter sensible heat is small (June 2020 means 15.7 vs 18.4 W m-2).")

# ----- pressure-level fields (same fields, same units at each level) ----
_TA_WHY = ("Air temperature on pressure level {p} hPa: BARRA2 ta{p} "
           "(air_temperature, K, cell_methods 'pressure: point') vs ERA5 "
           "pressure-level t 'Temperature' (K) at {p} hPa. Same field; June "
           "2020 domain means agree to <=0.2%.")
_Q_WHY = ("Specific humidity on pressure level {p} hPa: BARRA2 hus{p} "
          "(specific_humidity, kg/kg, reported as units '1') vs ERA5 "
          "pressure-level q 'Specific humidity' (kg kg-1) at {p} hPa. Same "
          "field (June 2020 means within 3-16%).")
_U_WHY = ("Eastward wind on pressure level {p} hPa: BARRA2 ua{p} "
          "(eastward_wind, m s-1) vs ERA5 pressure-level u 'U component of "
          "wind' (m s-1) at {p} hPa. Same field (component means can be "
          "small and noisy near zero; medians agree to a few %).")
_V_WHY = ("Northward wind on pressure level {p} hPa: BARRA2 va{p} "
          "(northward_wind, m s-1) vs ERA5 pressure-level v 'V component "
          "of wind' (m s-1) at {p} hPa. Same field.")
_W_WHY = ("Pressure-coordinate vertical velocity on level {p} hPa: BARRA2 "
          "wap{p} (lagrangian_tendency_of_air_pressure, Pa s-1, positive = "
          "subsidence, identical to ERA5's sign convention) vs ERA5 "
          "pressure-level w 'Vertical velocity (pressure)' (Pa s-1) at {p} "
          "hPa. Same field. NOTE: the BARRA2 wap files are packed with "
          "scale_factor 0.125 Pa s-1 (coarse quantisation, ~25% of values "
          "round to exactly 0) - a data-quality quirk, not a mapping issue.")
_ZG_WHY = ("Geopotential height on pressure level {p} hPa: BARRA2 zg{p} "
           "(geopotential_height, m) vs ERA5 pressure-level z 'Geopotential' "
           "(m2 s-2) at {p} hPa. Duals: height = geopotential / g with "
           "standard gravity g = 9.80665 m s-2, i.e. c = 1/9.80665 = "
           "0.10197. Verified: June 2020 zg500 mean 5759.6 m vs "
           "56502.7 x 0.10197 = 5761.4 m (rel. 4e-4).")

for _p in BARRA2_PRESSURE_LEVELS:
    _add(f"ta{_p}", "t", _p, 1.0, _TA_WHY.format(p=_p))
    _add(f"hus{_p}", "q", _p, 1.0, _Q_WHY.format(p=_p))
    _add(f"ua{_p}", "u", _p, 1.0, _U_WHY.format(p=_p))
    _add(f"va{_p}", "v", _p, 1.0, _V_WHY.format(p=_p))
    _add(f"wap{_p}", "w", _p, 1.0, _W_WHY.format(p=_p))
    _add(f"zg{_p}", "z", _p, 1.0 / STANDARD_GRAVITY, _ZG_WHY.format(p=_p))


# ---------------------------------------------------------------------------
# BARRA2 variables with no ERA5 counterpart
# ---------------------------------------------------------------------------
# Keyed by BARRA2 variable name; value documents why no equivalent exists.
UNMAPPED_BARRA2_VARIABLES: Dict[str, str] = {}

_NO_ERA5_DIAGNOSTIC = (
    "BARRA2-only severe-weather diagnostic computed by the UM "
    "post-processing; ERA5 provides no single-variable equivalent at "
    "/g/data/rt52/era5."
)
for _v in [
    "BWD03", "BWD06", "DCAPE", "EBWD", "EILbase", "EILdepth", "ESRHl",
    "ESRHr", "FZL", "LR03", "LR75", "MLCAPE", "MLCIN", "MLLCL", "MUCAPE",
    "MUCIN", "MUEL", "MULPL", "MULPLmixr", "MULPLpres", "MULPLtemp",
    "SRH01l", "SRH01r", "SRH03l", "SRH03r", "helicitymax", "helicitymin",
]:
    UNMAPPED_BARRA2_VARIABLES[_v] = _NO_ERA5_DIAGNOSTIC

UNMAPPED_BARRA2_VARIABLES["maxcolrefl"] = (
    "Maximum column radar reflectivity (dBZ): ERA5 has no radar-"
    "reflectivity or hydrometeor-reflectivity product."
)
UNMAPPED_BARRA2_VARIABLES["maxcolwa"] = (
    "Maximum column-vertical wind speed (m s-1): ERA5 provides only "
    "pressure-coordinate omega on fixed levels, not column maxima of "
    "geometric vertical velocity."
)
UNMAPPED_BARRA2_VARIABLES["flashrate"] = (
    "Lightning flash rate (m-2 s-1): ERA5 reanalysis contains no lightning "
    "product."
)
UNMAPPED_BARRA2_VARIABLES["fogfraction"] = (
    "Fog area fraction at 1.5 m: ERA5 has no fog-fraction field."
)
UNMAPPED_BARRA2_VARIABLES["prga"] = (
    "Graupel sediment rate (kg kg-1 s-1): ERA5's bulk microphysics has no "
    "graupel species."
)
UNMAPPED_BARRA2_VARIABLES["coltotdrym"] = (
    "Total column dry mass (kg m-2): ERA5 has no column-mass product (only "
    "sp and tcwv, from which it would have to be derived as sp/g - tcwv)."
)
UNMAPPED_BARRA2_VARIABLES["coltotwetm"] = (
    "Total column wet mass (kg m-2): ERA5 has no column-mass product "
    "(approximately sp/g, but that is a derived relation, not a variable)."
)
UNMAPPED_BARRA2_VARIABLES["ztp"] = (
    "Tropopause altitude (m): the ERA5 replica at rt52 has no tropopause "
    "product (tplb/tplt there are radio-duct 'trapping layer' heights)."
)
UNMAPPED_BARRA2_VARIABLES["prsnmax"] = (
    "Hourly maximum snowfall flux: ERA5 has no maximum-snowfall-rate "
    "diagnostic (only mean rates msr/lssfr and accumulations sf/lsf/csf)."
)
UNMAPPED_BARRA2_VARIABLES["prra"] = (
    "Large-scale rainfall rate: BARRA2's prra is the hourly MAXIMUM "
    "large-scale rain rate (cell_methods 'time: maximum over 1 hour'; June "
    "2020 mean 1.01e-4 kg m-2 s-1). ERA5's lsrr is the hourly MEAN large-"
    "scale rain rate (June 2020 mean 1.13e-5) - a factor ~9 apart, i.e. a "
    "different sampling definition, so no unit conversion can relate them."
)
UNMAPPED_BARRA2_VARIABLES["sfcWindmax"] = (
    "Hourly maximum 10 m wind speed: ERA5 has no maximum sustained-wind "
    "diagnostic (i10fg/10fg are gust products, a different quantity)."
)
UNMAPPED_BARRA2_VARIABLES["mrsos"] = (
    "Moisture in the upper soil column (kg m-2, depth coordinate 0.05 m): "
    "ERA5's nearest field swvl1 is volumetric soil water (m3 m-3) for a "
    "0-7 cm layer. The layer definitions differ and converting requires "
    "layer depth x water density (not a pure unit conversion); empirically "
    "the ratio mrsos/swvl1 is 240 and unstable."
)
UNMAPPED_BARRA2_VARIABLES["mrfsos"] = (
    "Frozen water content of the upper soil layer (kg m-2): ERA5 has no "
    "frozen-soil-water product (swvl1-4 are total volumetric water)."
)
UNMAPPED_BARRA2_VARIABLES["hurs"] = (
    "Near-surface relative humidity (%): ERA5 provides 2 m dewpoint "
    "temperature (2d) instead; RH must be derived via a non-linear "
    "(Clausius-Clapeyron) formula, so no scalar coefficient applies."
)
UNMAPPED_BARRA2_VARIABLES["huss"] = (
    "Near-surface specific humidity (1): ERA5 provides 2 m dewpoint (2d) "
    "rather than 2 m specific humidity; the conversion is non-linear."
)
UNMAPPED_BARRA2_VARIABLES["twiso"] = (
    "Isobaric wet-bulb temperature (K): no wet-bulb product exists in the "
    "rt52 ERA5 replica."
)
UNMAPPED_BARRA2_VARIABLES["twpse"] = (
    "Pseudo wet-bulb temperature (K): no wet-bulb product exists in the "
    "rt52 ERA5 replica."
)
UNMAPPED_BARRA2_VARIABLES["visibility"] = (
    "Visibility at 1.5 m (m): the rt52 ERA5 replica contains no visibility "
    "variable."
)
for _v, _h in [
    ("ta50m", "50 m"), ("ta100m", "100 m"), ("ta150m", "150 m"),
    ("ta200m", "200 m"), ("ta250m", "250 m"), ("ta1500m", "1500 m"),
]:
    UNMAPPED_BARRA2_VARIABLES[_v] = (
        f"Air temperature at {_h} above ground: ERA5 has no temperature "
        "product between the surface (2t/skt) and pressure levels."
    )
for _v, _h in [
    ("ua50m", "50 m"), ("ua150m", "150 m"), ("ua200m", "200 m"),
    ("ua250m", "250 m"), ("ua1500m", "1500 m"),
]:
    UNMAPPED_BARRA2_VARIABLES[_v] = (
        f"Eastward wind at {_h}: ERA5 provides winds only at 10 m "
        "(10u/10v) and 100 m (100u/100v), not at {_h}."
    )
for _v, _h in [
    ("va50m", "50 m"), ("va150m", "150 m"), ("va200m", "200 m"),
    ("va250m", "250 m"), ("va1500m", "1500 m"),
]:
    UNMAPPED_BARRA2_VARIABLES[_v] = (
        f"Northward wind at {_h}: ERA5 provides winds only at 10 m "
        "(10u/10v) and 100 m (100u/100v), not at {_h}."
    )
for _p in BARRA2_PRESSURE_LEVELS:
    UNMAPPED_BARRA2_VARIABLES[f"wa{_p}"] = (
        f"Geometric vertical velocity (m s-1) at {_p} hPa: ERA5 provides "
        f"only pressure-coordinate vertical velocity w (Pa s-1) - mapped to "
        f"wap{_p}. Converting omega to m s-1 requires air density "
        "(state-dependent), so no constant coefficient exists."
    )
UNMAPPED_BARRA2_VARIABLES["rsus"] = (
    "Surface upwelling shortwave (W m-2): ERA5 has no single upwelling-SW "
    "variable; it is derivable as (ssrd - ssr)/3600 (verified rel. 0.105 "
    "against BARRA2 June 2020)."
)
UNMAPPED_BARRA2_VARIABLES["rsuscs"] = (
    "Clear-sky surface upwelling shortwave: ERA5 has no single clear-sky "
    "upwelling-SW variable; derivable as (ssrdc - ssrc)/3600 (rel. 0.177)."
)
UNMAPPED_BARRA2_VARIABLES["rlus"] = (
    "Surface upwelling longwave (W m-2): ERA5 has no single upwelling-LW "
    "variable; derivable as (strd - str)/3600 (verified rel. 0.002 against "
    "BARRA2 June 2020)."
)
UNMAPPED_BARRA2_VARIABLES["rluscs"] = (
    "Clear-sky surface upwelling longwave: ERA5 has no single variable; "
    "derivable as (strdc - strc)/3600 (rel. 0.003)."
)
UNMAPPED_BARRA2_VARIABLES["rsut"] = (
    "TOA outgoing shortwave (W m-2): ERA5 has no single outgoing-SW "
    "variable; derivable as (tisr - tsr)/3600 (rel. 0.211)."
)
UNMAPPED_BARRA2_VARIABLES["rsutcs"] = (
    "Clear-sky TOA outgoing shortwave: ERA5 has no single variable; "
    "derivable as (tisr - tsrc)/3600 (rel. 0.061)."
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# Pre-computed unit-conversion lookup: BARRA2 variable name -> coefficient.
# Derived from VARIABLE_MAPPING at import time (single source of truth).
CONVERSION_LOOKUP: Dict[str, float] = {
    _name: _rec["conversion_coefficient"]
    for _name, _rec in VARIABLE_MAPPING.items()
}


def get_variable_mapping(barra2_var_name: str) -> Tuple[str, Optional[int], str]:
    """Return the ERA5 counterpart of a BARRA2 variable.

    Parameters
    ----------
    barra2_var_name:
        BARRA2 variable name, e.g. ``"tas"``, ``"ta850"``, ``"pr"``.

    Returns
    -------
    tuple ``(era5_var_name, era5_pressure_level, barra2_var_name)``
    where ``era5_pressure_level`` is the pressure level in hPa for
    pressure-level fields and ``None`` for surface fields.

    Raises
    ------
    KeyError
        If the name is not a BARRA2 variable, or is a BARRA2 variable that
        has no ERA5 counterpart (see ``UNMAPPED_BARRA2_VARIABLES``).
    """
    try:
        rec = VARIABLE_MAPPING[barra2_var_name]
    except KeyError:
        if barra2_var_name in UNMAPPED_BARRA2_VARIABLES:
            raise KeyError(
                f"BARRA2 variable {barra2_var_name!r} has no ERA5 "
                f"counterpart: {UNMAPPED_BARRA2_VARIABLES[barra2_var_name]}"
            ) from None
        raise KeyError(
            f"Unknown variable name {barra2_var_name!r}. "
            f"Mapped BARRA2 variables: {len(VARIABLE_MAPPING)}; unmapped "
            f"BARRA2 variables: {len(UNMAPPED_BARRA2_VARIABLES)}. See "
            f"list_mapped_variables() / list_unmapped_variables()."
        ) from None
    return (rec["era5_var"], rec["era5_level"], barra2_var_name)


def get_unit_conversion_coefficient(barra2_var_name: str) -> float:
    """Return the scalar unit-conversion coefficient for a BARRA2 variable.

    The coefficient ``c`` satisfies ``<BARRA2 value> == <ERA5 value> * c``
    in the numerically-close sense (the datasets are different models, so
    values never match exactly). It is 1.0 where ERA5 and BARRA2 share the
    same units and sign convention; non-trivial coefficients arise from
    genuine unit dualities (accumulations vs fluxes, fraction vs percent,
    geopotential vs height) and sign-convention flips.

    The value is returned from a pre-computed lookup table; this function
    never touches variable data.

    Raises
    ------
    KeyError
        If the name is unknown or has no ERA5 counterpart (same behaviour
        as ``get_variable_mapping``).
    """
    try:
        return CONVERSION_LOOKUP[barra2_var_name]
    except KeyError:
        # reuse the diagnostics-rich error path of get_variable_mapping
        get_variable_mapping(barra2_var_name)  # noqa: B011 - always raises
        raise  # pragma: no cover - unreachable


def is_mapped(barra2_var_name: str) -> bool:
    """True iff the BARRA2 variable has an ERA5 counterpart mapping."""
    return barra2_var_name in VARIABLE_MAPPING


def list_mapped_variables() -> List[str]:
    """Sorted list of all BARRA2 variable names that map to ERA5."""
    return sorted(VARIABLE_MAPPING)


def list_unmapped_variables() -> List[str]:
    """Sorted list of all BARRA2 variable names with no ERA5 counterpart."""
    return sorted(UNMAPPED_BARRA2_VARIABLES)


def iter_mappings() -> Iterator[Tuple[str, Optional[int], str]]:
    """Iterate all mapping tuples ``(era5_var, era5_level, barra2_var)``."""
    for barra2 in sorted(VARIABLE_MAPPING):
        rec = VARIABLE_MAPPING[barra2]
        yield (rec["era5_var"], rec["era5_level"], barra2)
