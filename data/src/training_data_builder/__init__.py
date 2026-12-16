"""training_data_builder: ERA5 -> BARRA-C2 latent training-set construction.

The package pairs three concerns:

* :mod:`training_data_builder.variable_mapping` — the ERA5 <-> BARRA2
  variable equivalence table (single source of truth, vendored from the
  mapping module of the template project);
* :mod:`training_data_builder.training_data` — xarray loading of
  ``(ERA5 input, BARRA-C2 target)`` training crops on the AUST-04 grid,
  including the time-invariant ``orog`` / ``sftlf`` fields and the NaN
  imputation logic;
* :mod:`training_data_builder.latent_encoding` — the causal
  optimal-codec + Qwen-Image-2.1-VAE latent encoding of a loaded sample;
* :mod:`training_data_builder.build_training_set` — the ray-parallel
  driver that shards latents into a zarr training set;
* :mod:`training_data_builder.sampler` — the seeded (time, crop) sampler.

The optimal codec and the Qwen-Image-2.1 VAE are vendored under
:mod:`optimal_codec_qwen_vae` (top-level import) so this project is
self-contained.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
