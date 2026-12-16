# training-data-builder

Build **latent** training sets for ERA5 → BARRA-C2 downscaling with the
KKT-optimal codec and the Qwen-Image-2.1 continuous VAE, parallelised
with ray actors and sharded into zarr.

A training sample is the tuple `(training_input, training_target)`:

* `training_input` = an **ERA5** variable crop (resampled to the target
  grid) **plus** the BARRA-C2 static fields `orog` (orography, m) and
  `sftlf` (land-sea fraction, %) crops;
* `training_target` = the **BARRA-C2** variable that is the equivalent
  of the ERA5 input (equivalences + unit-conversion coefficients live in
  `variable_mapping.py`, the single source of truth).

Each of the four physical crops is mapped to a grey image by its **own**
optimal-codec compander and encoded to VAE latents (`rgb_opaque`
adaptation), then stored as

```
input  (N, 192, 16, 16) = concat(latent(era5 var), latent(orog), latent(sftlf))   # channel axis
target (N,  64, 16, 16) = latent(barra2 var)
```

per 256×256 crop (192 = 3 × 64 latent channels; 16 = 256 / 16× VAE
compression).

---

## 1. Onboarding (for agents with zero context)

Read in this order:

1. this README (§2 for commands, §5 for the layout);
2. `src/training_data_builder/variable_mapping.py` — which BARRA2
   variables exist, their ERA5 counterparts, unit coefficients;
3. `src/training_data_builder/training_data.py` — how a
   `(query_time, crop)` task becomes four physical crops (note the
   env-overridable dataset roots);
4. `src/training_data_builder/latent_encoding.py` — the causal
   codec→VAE encoding (short, heavily commented);
5. `src/training_data_builder/build_training_set.py` — the ray driver
   (its running-stats half, incl. the pooled merge, is reused by
   `merge_shard_stats.py`, the entrypoint's post-shard merger);
6. `src/optimal_codec_qwen_vae/README.md` — the vendored library's own
   onboarding (codec theory, VAE port, measured performance).

### 1.1 Environment (NCI Gadi)

> **VENDORED INTO BARRADIFF (adaptation note).** This tree is vendored
> into the barradiff codebase at `codebase/data`.  

* **Python**: `uv sync`

* **Run everything through uv from this repo**
  (`--no-sync` is mandatory — §6, gotcha G1):

  ```bash
  source scripts/env.sh
   uv run --no-sync pytest tests -q          # full suite (needs checkpoint+data+ray): ~10.5 min, 539 tests
   uv run --no-sync pytest tests -q -m "not qwenvae and not barra and not ray"   # hermetic: ~70 s, 476 tests
  uv run --no-sync python -m training_data_builder.build_training_set --help
  ```

| resource | location | override |
|---|---|---|
| Qwen-Image-2.1 VAE checkpoint (1.35 GB) | `/g/data/dk92/data/BARRADiff/barradiff_qwen2.1_vae_with_optimal_codec/qwen2.1_image_vae/diffusion_pytorch_model.safetensors` | `$QWEN_VAE_CKPT_PATH` |
| BARRA-C2 1hr reanalysis | `/g/data/ob53/BARRA2/.../BARRA-C2/v1/1hr` | `$TDB_BARRA2_1HR_ROOT` |
| BARRA-C2 fx (orog/sftlf) | `.../BARRA-C2/v1/fx` | `$TDB_BARRA2_FX_ROOT` |
| ERA5 single levels | `/g/data/rt52/era5/single-levels/reanalysis` | `$TDB_ERA5_SINGLE_LEVELS_ROOT` |
| ERA5 pressure levels | `/g/data/rt52/era5/pressure-levels/reanalysis` | `$TDB_ERA5_PRESSURE_LEVELS_ROOT` |

The `TDB_*` overrides exist for the hermetic test suite, which builds
**synthetic mini-datasets with closed-form analytic fields**
(`tests/generate_synthetic_datasets.py`) — every target/fx crop value is
exactly predictable, so loader regressions are caught without the
multi-TB real data.

### 1.2 Build a training set

```bash
# list the variables that may be built (one mapped BARRA2 name per line):
scripts/print_all_barra2_variables.py

# one variable, two shards (seeds 0 and 100 = the --seed-list default),
# shards zipped + verified, per-shard stats merged:
scripts/run_build_sharded_training_set.sh \
    --var-name tas --num-samples-per-shard 2000 \
    --output-root /g/data/pp66/.../my_output \
    --start-time 2020-01-01T00:00:00 --end-time 2022-12-31T23:00:00 \
    --max-workers 12
# -> /g/data/pp66/.../my_output/data/tas.0.zarr.zip, tas.100.zarr.zip
#    + merged running stats in my_output/stats/tas_inp.pt, tas_tgt.pt

# or a single unsharded build:
uv run --no-sync python -m training_data_builder.build_training_set \
    --var ta850 --total-samples 500 --output-root /path/out --seed 0
```

Entrypoint CLI: `--var-name` (BARRA2 name, must be *mapped*),
`--num-samples-per-shard`, `--output-root` — all three **required**;
optional with defaults: `--seed-list` (whitespace- or comma-separated
shard seeds, default `"0 100"`; non-negative integers, no duplicates),
`--start-time`/`--end-time` (sampler window, default = the builder's
own).  Every other argument is forwarded to the builder (e.g.
`--max-workers`), except `--var`/`--total-samples`/`--seed`, which the
wrapper owns — a forwarded copy would override the shard loop
(argparse: last occurrence wins).  Usage errors exit 2 with the
offending option named.

Builder CLI: `--var` (BARRA2 name, must be *mapped*), `--total-samples`,
`--output-root`, `--seed`, `--max-workers`, `--patch-size` (default 256,
multiple of 16), `--start-time/--end-time` (sampler window),
`--shape-probe-time`.  `TDB_USE_TINY_VAE=1` swaps in a seeded tiny VAE
(2× compression) for smoke runs without the checkpoint.

Resume: safe to re-run with a larger `--total-samples` on the same
output root — completed task indices are checkpointed in
`<output-root>/tasks/<var>.json` and their zarr slots are kept
bit-for-bit; only missing samples are computed (tested).

Running statistics: every build also folds each accepted sample into
per-channel **pooled** mean / unbiased-variance accumulators and
persists them after every sample to `<output-root>/stats/<var>_inp.pt`
and `<var>_tgt.pt` (torch state dicts: `running_mean`, `running_var`,
`num_batches_tracked`, `num_values_tracked`; float64).  They describe
exactly the rows in `data/` — the driver reconciles them against the
store at startup and rebuilds them from the stored latents whenever
they disagree, so torn/stale/missing files (and pre-stats-era output
roots) self-heal (§4.9, tested).  The sharded entrypoint additionally
parks each shard's stats per seed (`<tmp>/stats_<seed>/`) and, once
every shard has landed in `data/`, merges them into ONE pooled state
installed as `<output-root>/stats/<var>_inp.pt` / `<var>_tgt.pt` — the
statistics of the whole sharded set (exact pooled Welford merge,
order-independent; `training_data_builder.merge_shard_stats`).  The
merger is fail-loud: a missing / torn / empty / side-mismatched shard
stats file aborts the run instead of installing stats that silently
describe less data than `data/` contains (tested).

### 1.3 Read a shard

```python
import zarr
from zarr.storage import ZipStore
ds = zarr.open_group(ZipStore("tas.0.zarr.zip", mode="r"), mode="r")
x, y = ds["input"][:], ds["target"][:]     # (N,192,16,16), (N,64,16,16) float32
ds.attrs["input_channel_layout"]           # ['tas[0:64]', 'orog[64:128]', 'sftlf[128:192]']
```

Provenance attrs on the group: `var_name`, `patch_size`,
`channel_mode`, `latent_spatial_compression`,
`latent_channels_per_field`, input/target channel layouts,
`unit_conversion`, both path templates.

### 1.4 The Python API (used by tests, reusable elsewhere)

```python
from training_data_builder.training_data import (get_c2_training_pair_templates,
    get_training_sample, get_target_shape)
from training_data_builder.latent_encoding import encode_training_sample
from optimal_codec_qwen_vae import QwenVAERunner

templates = get_c2_training_pair_templates()          # 128 (era5_tpl, level, barra2_tpl) tuples
tpl = [t for t in templates if "tas_AUST-04" in t[-1]][0]
sample = get_training_sample(query_time, crop_x, crop_y, 256, 256, [tpl])
# sample: input (1,256,256), input_orog, input_sftlf, target, names, unit_conversion...
runner = QwenVAERunner(channel_mode="rgb_opaque", expected_size=None)
data = encode_training_sample(runner,
    {k: sample[k] for k in ("input", "input_orog", "input_sftlf", "target")},
    sample_time=query_time)      # causal contract enforced inside
# data["input"] (1,192,1,16,16), data["target"] (1,64,1,16,16)
```

---

## 2. The pipeline in one page

```
(query_time, crop_x, crop_y, 256, template)          [seeded TrainingSampler]
   │ VaeWorker.get_training_data (ray actor, 1 CPU each)
   │ get_training_sample(t, 0, 0, W, H)   full AUST-04 domain ONCE per task
   │                                       (avoids cv2.resize tiling artifacts)
   ▼
4 physical crops (256×256 float32, NaN-free):
   input (ERA5 var, bicubic-resized onto the target grid) / input_orog /
   input_sftlf / target (BARRA2 var)
   │ per field: fresh CompanderCodec (α=0.5, K=64, σ=4, adapt λ=1, seed 0)
   │ codec.train_bin_edges(train_crop)     ← train_crop is the FULL-DOMAIN
   │                                        field of the SAME time step
   │                                        (causal: train_time == sample_time)
   │ codec.encode(crop) → grey [0,255]
   ▼
runner.encode_latents((4,H,W) grey)  → (4, 64, 1, 16, 16)   rgb_opaque:
   grey→(g,g,g,1)→[0,1]→2x−1→ VAE posterior-mode latents
   ▼
data['input'] = concat(input, orog, sftlf) on the channel axis → (1,192,1,16,16)
data['target'] = target latent                               → (1,64,1,16,16)
   ▼ zarr (driver process only): squeeze batch+frame axes → (192,16,16)/(64,16,16)
```

Driver loop (inherited from the original template; its running stats
re-added, bug-fixed — §4.9): submit tasks round-robin over workers →
`ray.wait` drain → on exception or NaN latents re-draw `(time, crop)`
under the same sample idx → write zarr → checkpoint idx (JSON) → fold
the sample into the running stats (atomic `.pt` save) → abort a task
after 30 attempts.

### 2.1 The causality contract (must not be violated)

`codec.train_bin_edges(train_sample_crop)` may only see time steps
**≤** the time step of the crop being encoded.  Enforcement:
`latent_encoding.assert_train_time_causal(train_time, sample_time)`
raises `ValueError` on `train_time > sample_time`; equality is allowed.
The worker trains on the full-domain fields of the *same* query time
(richer climatology estimate, still causal).  With the shipped serving
config (`adapt=True, adapt_lambda=1.0`) the served map is rebuilt from
the crop alone, so the latents are **bit-identical** to the
train-on-the-crop-itself default — pinned by a test
(`test_lambda1_serving_is_crop_adaptive`).  Bin edges are never
serialised (no `save_bin_edges` anywhere): the training task is
latent→latent.

---

## 3. Codebase structure

```
src/training_data_builder/
├── variable_mapping.py     # ERA5↔BARRA2 equivalence table + unit coefficients (vendored
│                           #   from the template project; single source of truth)
├── training_data.py        # get_c2_training_pair_templates() (derived from the mapping),
│                           #   get_target_shape, impute_nan (template-verbatim),
│                           #   get_training_sample (+ orog/sftlf fx crops, TDB_* root overrides)
├── sampler.py              # seeded (time, crop) sampler (template-verbatim)
├── latent_encoding.py      # causal codec→VAE encoding, concat contract, validation
├── build_training_set.py   # VaeWorker + ray driver + zarr schema + CLI
│                           #   + resume-safe running stats & exact pooled
│                           #   merge (§4.9) + the cluster-ownership
│                           #   policy & verified teardown (§4.10, G15)
└── merge_shard_stats.py    # CLI: pool per-shard running stats into one
                            #   state (<var>_{inp,tgt}.pt); invoked by the
                            #   entrypoint after all shards land
src/optimal_codec_qwen_vae/ # VENDORED library (codec, VAE port, runner, pipeline, metrics)
tests/
├── conftest.py             # thread pinning, synthetic-tree fixtures, tiny/real VAE fixtures
├── helpers.py              # shared test helpers (NOT conftest — see gotcha G9)
├── generate_synthetic_datasets.py  # analytic ERA5+BARRA2 tree factory (the test oracles)
├── generate_fixtures.py    # analytic physical-field archetypes (vendored)
├── test_variable_mapping.py, test_training_data.py, test_sampler.py,
├── test_latent_encoding.py, test_build_training_set.py,
├── test_running_stats.py, test_merge_shard_stats.py,
├── test_ray_lifecycle.py   # the ray cluster-ownership contract: attach
│                           #   policy, actor-kill-before-disconnect,
│                           #   verified teardown (unit/fake-ray + real
│                           #   clusters; see §4.10, G15)
└── vendor/                 # the vendored library's own 296-test acceptance suite
scripts/
├── env.sh                  # PBS-aware environment (caches, threads, ray/uv switches)
├── print_all_barra2_variables.py  # stdout: one mapped BARRA2 variable name per
│                           #   line (the valid --var-name list)
└── run_build_sharded_training_set.sh   # entrypoint: one shard per --seed-list seed,
                                        #   zip + verify each, merge the shards'
                                        #   running stats, wait for each seed's ray
                                        #   teardown between seeds (G15)
                                        #   (option CLI; see §1.2)
```

Markers: `qwenvae` (needs the 1.35 GB checkpoint), `barra` (needs
/g/data datasets), `ray` (boots a real local cluster) — all auto-skip
with explicit reasons when the resource is absent.

Test-suite map (every file justifies the defect risks it mitigates in
its docstrings):

| file | covers | key oracles |
|---|---|---|
| test_variable_mapping.py | templates ≡ mapping table; coefficients | unit algebra (1000/3600, 1/3600, ×100, 1/g, sign flips) |
| test_training_data.py | root overrides, impute_nan, get_training_sample | analytic synthetic fields: target/fx crops **exact**; NaN block imputed; time selection via diurnal term; failure paths |
| test_sampler.py | determinism, bounds, degenerate configs | same-seed sequences; every hour reachable |
| test_latent_encoding.py | concat order, per-field codec isolation, causality, validation | slot-tagged stub runner; spy codec; λ=1 bit-identity; tiny + released VAE geometry |
| test_build_training_set.py | zarr schema, runtime_env gotchas, worker contract, driver loop, running-stats driver paths | fake-ray cluster (retry/NaN/abort/resume); exact numpy oracle over the built store + heal paths (missing/torn stats, shrunk schema); real-ray e2e; 60→100-sample ray+oracle e2e; full-fidelity ray+barra+qwenvae build |
| test_running_stats.py | pooled running stats: accumulation semantics, validation, persistence, rebuild-from-store, exact pooled merge | exact float64 numpy oracle (mean, ddof=1 var); Welford chunk/order independence; merge order/associativity/empty-operand boundaries; resume round-trip; atomic save; self-healing load; torn pairs / corrupt rows |
| test_merge_shard_stats.py | shard-stats merger CLI: pooled oracle, fail-loud policies, CLI contract, real-ray two-shard integration | exact numpy oracle over the union of shards (unequal sizes/channels); order independence; stale-file replacement; aborts on missing dir/side file, torn file, 0-sample shard, side-count disagreement, cross-shard channel mismatch, foreign state dict (previous output untouched); argparse usage errors; real builder shards + real merge vs pooled oracle |
| test_run_build_sharded_training_set.py | entrypoint CLI + shard loop + stats merge + the stale-ray teardown guard (bash) | sourced-`parse_args` happy/boundary/failure paths; full script runs with a stubbed `uv` writing real zarr stores + stats files (seed order, forwarded args, zip dotfiles, per-pid `wait` propagation, failure aborts); merge wiring (per-seed dirs in order, one merge, stale stats replaced) and merged-state numpy oracle over all landed zips; merge failure aborts without installing stats; the between-seeds ray-teardown guard (self-exit wait, timeout SIGKILL, pre-existing clusters untouched, un-reapable → abort, probe scoped to this job's temp dir) and a real two-seed run that proves the clusters never overlap |
| test_ray_lifecycle.py | the builder's ray cluster-ownership contract (§4.10): attach policy, actor-kill-before-disconnect, verified teardown | `resolve_attach_address` policy (own-cluster default, $RAY_ADDRESS precedence incl. `auto` opt-in, live `ray start` file attach, stale/malformed file self-heal, temp-dir isolation); `_kill_worker_actors` (all killed no-restart, one dead actor doesn't stop the rest, empty no-op); driver lifecycle on a fake ray (no `address="auto"` ever, owned → wait-shutdown + actor-kill, attached → disconnect-only + actor-kill, task-abort & pre-actor exception paths still tear down without masking); real clusters: a FOREIGN live (driver-less) cluster is ignored, a foreign cluster killed MID-BUILD no longer kills the build (the production crash, neutralised), $RAY_ADDRESS attach keeps the user's cluster and leaves no actor, a dead `ray start` file self-heals, and a completed build leaves the machine-wide ray process set exactly as before |
| test_print_all_barra2_variables.py | variable-listing helper | stdout ≡ `list_mapped_variables()` exactly; isolated-mode (no site-packages) import; orphaned-copy failure path |
| vendor/ | the vendored codec+VAE library | upstream's own 296-test suite, unmodified |

