"""Generate downscaled BARRA-C2 fields with a trained flow-matching DiT.

Inference pipeline, tile by tile over the full AUST-04 domain:

* **Encode (conditioning)**: every 256x256 tile of the domain is encoded
  exactly like the training worker built the training shards - each
  physical field (the ERA5 variable resampled onto the target grid,
  the BARRA-C2 ``orog`` and ``sftlf`` fields, and the BARRA-C2 target)
  passes through its own deterministic optimal-codec compander, the
  grey images go through the continuous VAE, and the latents are
  concatenated on the channel axis (input = variable + orog + sftlf
  latents; 3 x 64 = 192 channels).  The latents are normalised with
  the training set's pooled running statistics - the identical
  normalisation the training dataset applies - so there is no
  training/inference mismatch anywhere in the conditioning path.
* **Sample**: the target latent tile is produced by integrating the
  rectified-flow ODE ``dx/dt = v(x, t)`` from pure noise (t = 1) to
  data (t = 0) with the trained velocity network (the two-stream DiT)
  - :func:`flow_sampler`, with optional classifier-free guidance
  (the network was trained with a fraction of samples' variable
  latents zeroed, so the unconditional path is well-defined).
* **Decode**: the sampled latent is denormalised, decoded by the VAE
  to a grey image and mapped back to physical units by the target
  field's optimal-codec decoder - the exact inverse of the protocol
  that produced the training target latents.  Tiles are blended with
  linear overlap weights into the full-domain prediction, which is
  saved as a .pth file (raw BARRA2 physical units) plus comparison
  plots.

Checkpoints are read in the exact format the trainer's
``training/checkpointer.py`` writes (``<run_dir>/<api>/<step>/`` with
full-tensor ``model_state_dict.pt`` / ``ema_state_dict.pt.N`` and
``training_states.pt`` carrying the recorded ``model_args`` needed to
rebuild the network); the EMA weights are used by default.

Runs on CPU and CUDA (the device is auto-detected).
"""

import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import argparse
import logging
import math
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import xarray as xr

# Make the codebase and the data pipeline importable from anywhere.
REPO_ROOT = Path(__file__).resolve().parent
for _path in (str(REPO_ROOT), str(REPO_ROOT / 'data' / 'src')):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from models import build_velocity_model
from training.checkpointer import (EMA_CHECKPOINT, MODEL_CHECKPOINT,
                                   STATES_CHECKPOINT, get_latest_checkpoint_folder)
from training.rectified_flow import EulerSolver, HeunSolver
from training_data_builder.build_training_set import (
    QWEN_LATENT_CHANNELS, make_vae_runner, resolve_spatial_compression,
)
from training_data_builder.latent_encoding import (
    DEFAULT_CHANNEL_MODE, INPUT_LATENT_FIELDS, encode_training_sample,
    make_serving_codec, validate_patch_size,
)
from training_data_builder.training_data import (
    get_c2_training_pair_templates, get_target_shape, get_training_sample,
)

warnings.filterwarnings('ignore', 'You are using `torch.load` with `weights_only=False`')
warnings.filterwarnings('ignore', '1Torch was not compiled with flash attention')

#: Input latent channels of the conditioning (variable + orog + sftlf
#: latents concatenated on the channel axis - the training ``input`` rows).
INPUT_Z_CHANNELS = len(INPUT_LATENT_FIELDS) * QWEN_LATENT_CHANNELS

#: Target latent channels (the training ``target`` rows).
TARGET_Z_CHANNELS = QWEN_LATENT_CHANNELS


def get_logger(name):
    logger_name = f'_logger_{name}'
    if logger_name in sys.modules:
        return sys.modules[logger_name]

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    fmt = '[%(asctime)s %(filename)s %(lineno)d %(levelname)s]: %(message)s'
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(
        logging.Formatter(fmt=fmt, datefmt='%Y-%m-%d %H:%M:%S'))
    logger.addHandler(console_handler)

    sys.modules[logger_name] = logger
    return logger


def plot(image1, image2, image1_title, image2_title, output_file_path):
    # matplotlib is imported lazily: only the plotting below needs it,
    # and its import chain is heavy (and noisy on some stacks).
    from matplotlib import pyplot as plt

    cmap = 'viridis'

    fig = plt.figure(figsize=(22, 11), dpi=80)
    ax1 = fig.add_subplot(121)
    xr.DataArray(image1).plot.imshow(ax=ax1, robust=True, cmap=cmap, add_colorbar=False)
    plt.title(image1_title, fontsize=22)
    plt.axis('off')

    ax2 = fig.add_subplot(122)
    xr.DataArray(image2).plot.imshow(ax=ax2, robust=True, cmap=cmap, add_colorbar=False)
    plt.title(image2_title, fontsize=22)
    plt.axis('off')

    plt.subplots_adjust(wspace=0.025, hspace=0.05)

    plt.savefig(output_file_path, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------
# Qwen VAE + optimal codec integration (training-consistent)
# ---------------------------------------------------------------------------

def load_latent_stats(stats_root, var_name, device):
    """Load the training set's pooled running latent statistics.

    Reads ``<stats_root>/<var_name>_inp.pt`` / ``_tgt.pt`` (the state
    dicts the training-set builder persists - the pooled per-channel
    mean / unbiased variance of exactly the zarr rows) and reshapes
    them for broadcasting against ``(1, C, h, w)`` latents.

    The channel counts are validated against this pipeline's geometry
    (192 input / 64 target latent channels): a mismatch means
    ``--stats-root`` points at a training set built with a DIFFERENT
    VAE or protocol.  Normalising latents with foreign statistics would
    silently feed the network garbage - the loudest
    train/inference mismatch there is - so it must fail here, not
    sample noise for hours first.
    """
    stats_root = Path(stats_root)
    inp_stats_path = stats_root / f'{var_name}_inp.pt'
    assert inp_stats_path.is_file(), \
        f'input stats file not found: {inp_stats_path}'

    tgt_stats_path = stats_root / f'{var_name}_tgt.pt'
    assert tgt_stats_path.is_file(), \
        f'target stats file not found: {tgt_stats_path}'

    inp_state_dict = torch.load(inp_stats_path, weights_only=True)
    tgt_state_dict = torch.load(tgt_stats_path, weights_only=True)

    # Cast to float32: the persisted buffers are float64, but the
    # latents being normalised are float32 (and the network is a
    # float32 model - a float64 stat would PROMOTE the latents to
    # float64 and crash/mis-type the sampler).  The training dataset
    # applies the same float32 cast, so the normalisation is bit
    # identical between training and inference.
    stats_shape = (1, -1, 1, 1)
    stats = {
        'inp_mean': inp_state_dict['running_mean'].to(device=device, dtype=torch.float32).view(stats_shape),
        'inp_std': inp_state_dict['running_var'].to(device=device, dtype=torch.float32).sqrt().view(stats_shape),
        'tgt_mean': tgt_state_dict['running_mean'].to(device=device, dtype=torch.float32).view(stats_shape),
        'tgt_std': tgt_state_dict['running_var'].to(device=device, dtype=torch.float32).sqrt().view(stats_shape),
    }

    for side, expected_channels in (('inp', INPUT_Z_CHANNELS),
                                    ('tgt', TARGET_Z_CHANNELS)):
        got_channels = stats[f'{side}_mean'].shape[1]
        if got_channels != expected_channels:
            raise RuntimeError(
                f'the {side} running stats in {stats_root} describe '
                f'{got_channels} latent channels, but this pipeline '
                f'produces {expected_channels} '
                f'({" ".join(INPUT_LATENT_FIELDS)} x {QWEN_LATENT_CHANNELS} '
                f'for the input, {QWEN_LATENT_CHANNELS} for the target). '
                f'The stats come from a training set built with a '
                f'different VAE or protocol - normalising with them '
                f'would be a silent train/inference mismatch.')
        for key in (f'{side}_mean', f'{side}_std'):
            if not torch.isfinite(stats[key]).all():
                raise RuntimeError(
                    f'the {side} running stats in {stats_root} contain '
                    f'non-finite values; the normalisation would poison '
                    f'every latent with NaN.')
        if not bool((stats[f'{side}_std'] > 0).all()):
            raise RuntimeError(
                f'the {side} running stats in {stats_root} contain a '
                f'zero-variance channel (std == 0): normalising with it '
                f'divides by zero and the conditioning latents become '
                f'infinite - a degenerate or corrupt stats file must '
                f'fail here, not hours later inside the sampler.')
    return stats


def encode_tile(runner, fields, hh_start, hh_end, ww_start, ww_end,
                query_time):
    """Encode one tile exactly like the training worker, keeping the
    target field's codec for the decode side.

    The latents come from ``encode_training_sample`` - the very function
    the training worker uses to build the training shards - fed the
    tile's crops and the FULL-DOMAIN fields as the causal codec
    training crops (``train_time == sample_time``, the worker's exact
    call): the conditioning path is therefore bit-identical to training
    by construction.

    The returned ``target_codec`` is rebuilt with the same deterministic
    recipe (a fresh seeded serving codec, bin edges trained on the
    full-domain target of the query time, its lambda=1 crop-adaptive
    serving map probed by encoding the co-located target crop).  With
    the shipped adaptive config the served map is a pure function of
    the crop, so this rebuild IS the map that encoded the training
    target latents for this (time, crop) - the decode side inverts the
    exact protocol the sampled latent lives in.
    """
    crops = {
        'input': fields['input'][hh_start:hh_end, ww_start:ww_end],
        'input_orog': fields['input_orog'][hh_start:hh_end, ww_start:ww_end],
        'input_sftlf': fields['input_sftlf'][hh_start:hh_end, ww_start:ww_end],
        'target': fields['target'][hh_start:hh_end, ww_start:ww_end],
    }
    data = encode_training_sample(
        runner, crops,
        sample_time=query_time,
        train_crops=fields,
        train_time=query_time,
    )

    target_codec = make_serving_codec()
    target_codec.train_bin_edges(fields['target'])
    # probing the crop rebuilds the serving map from the crop alone
    # (adapt_lambda=1): the map the training encode served for this tile
    target_codec.encode(crops['target'])

    return data, target_codec


def decode_tile(runner, target_codec, z):
    """Decode a sampled target latent tile back to physical units.

    The inverse of the training target encoding:
    ``z`` (1, 64, h, w) normalised-space latent -> denormalise ->
    VAE decode (the value-inverse of the training encode, grey estimate
    in [0, 255]) -> optimal-codec decode with the target field's
    crop-adaptive map -> (patch_size, patch_size) float32 field in
    BARRA2 physical units.
    """
    z = z.detach().to(dtype=torch.float32).cpu().numpy()
    grey = runner.decode_latents(z)          # (1, patch, patch) [0, 255]
    field = target_codec.decode(np.ascontiguousarray(grey[0]))
    if not np.isfinite(field).all():
        raise ValueError(
            'the decoded tile contains non-finite values - the sampled '
            'latent itself is non-finite (a broken checkpoint or a '
            'degenerate sampler setting); saving it would silently '
            'produce a NaN prediction field')
    return field


def blend_h(a, b, overlap):
    w = torch.arange(overlap, dtype=a.dtype, device=a.device) / (overlap - 1)
    w = w.view(1, 1, 1, -1)
    blend = a[..., -overlap:] * (1 - w) + b[..., :overlap] * w
    return torch.cat([blend, b[..., overlap:]], dim=-1)


def blend_v(a, b, overlap):
    w = torch.arange(overlap, dtype=a.dtype, device=a.device) / (overlap - 1)
    w = w.view(1, 1, -1, 1)
    blend = a[..., -overlap:, :] * (1 - w) + b[..., :overlap, :] * w
    return torch.cat([blend, b[..., overlap:, :]], dim=-2)


# ---------------------------------------------------------------------------
# The rectified-flow ODE sampler (with classifier-free guidance)
# ---------------------------------------------------------------------------

def flow_sampler(
    net, noise, cond,
    num_steps=32, guidance=1.0, solver='euler', shift=1.0,
    cfg_drop_channels=QWEN_LATENT_CHANNELS,
    dtype=torch.float32,
):
    """Sample a target latent by integrating the rectified-flow ODE.

    The trained network is the velocity field ``v(x, t)`` of the ODE
    ``dx/dt = v(x, t)`` with the rectified-flow convention ``t = 1`` =
    pure noise, ``t = 0`` = data: generation starts at ``x ~ N(0, I)``
    at ``t = 1`` and integrates down to ``t = 0``.

    Args:
        net: the velocity network, callable as
            ``net(x_t, t, image_cond=cond) -> v`` (same shape as x_t).
        noise: the initial state (1, C, h, w), drawn by the caller from
            a seeded generator.
        cond: the conditioning latents (1, 192, h, w).
        num_steps: solver updates (>= 1); the timestep grid has
            ``num_steps + 1`` points, endpoints included.
        guidance: classifier-free guidance strength; 1.0 disables it.
            The guided velocity is
            ``v_uncond + guidance * (v_cond - v_uncond)`` where the
            unconditional leg sees the variable latents zeroed (the
            network was trained with exactly that dropout).
        solver: 'euler' (1 model call per step) or 'heun' (2nd order,
            2 calls per step).
        shift: SD3-style timestep shift (1.0 = uniform grid); moves the
            solver's interior steps toward the noisy end for shift > 1
            without changing the ODE.
        cfg_drop_channels: leading conditioning channels zeroed for the
            unconditional leg (the variable latents; orog and sftlf
            stay conditioned).

    Returns:
        The sampled latent (1, C, h, w) in ``dtype``.
    """
    if guidance < 1.0:
        raise ValueError(
            f'guidance must be >= 1.0 (values < 1 extrapolate away from '
            f'the conditioning), got {guidance}')

    def velocity(x, t, *, image_cond):
        v = net(x, t, image_cond=image_cond).to(dtype)
        if guidance == 1.0:
            return v
        uncond = torch.cat(
            [torch.zeros_like(image_cond[:, :cfg_drop_channels]),
             image_cond[:, cfg_drop_channels:]],
            dim=1,
        )
        ref = net(x, t, image_cond=uncond).to(dtype)
        return ref.lerp(v, guidance)

    if solver == 'euler':
        solver_obj = EulerSolver(num_steps=num_steps, shift=shift)
    elif solver == 'heun':
        solver_obj = HeunSolver(num_steps=num_steps, shift=shift)
    else:
        raise ValueError(f"solver must be 'euler' or 'heun', got {solver!r}")

    return solver_obj.sample(
        velocity,
        x=noise.to(dtype),
        model_kwargs=dict(image_cond=cond.to(dtype)),
    )


# ---------------------------------------------------------------------------
# Checkpoint loading (the trainer's checkpointer format)
# ---------------------------------------------------------------------------

def resolve_checkpoint(net_path):
    """Resolve ``--net`` to ``(checkpoint_dir, step)``.

    Accepted inputs:

    * a training run directory (``<run_dir>`` containing
      ``dtensor_api/`` or ``dcp_api/`` step folders) - the latest step
      is selected;
    * an api directory (``<run_dir>/dtensor_api``) - latest step;
    * a step directory (``.../<step>`` containing
      ``model_state_dict.pt``) - used verbatim;
    * a bare state-dict ``.pt`` file - used verbatim (step None; the
      network architecture must then be reconstructable, see
      :func:`load_network`).

    Raises:
        ValueError: if nothing checkpoint-shaped is found at the path.
    """
    path = Path(net_path)
    if path.is_file():
        return path, None
    if not path.is_dir():
        raise ValueError(f'--net path does not exist: {net_path}')

    if (path / MODEL_CHECKPOINT).is_file():
        step = int(path.name) if path.name.isdigit() else None
        return path, step

    for api in ('dtensor_api', 'dcp_api'):
        api_dir = path / api
        if api_dir.is_dir():
            step = get_latest_checkpoint_folder(str(api_dir))
            if step is None:
                raise ValueError(
                    f'no numbered checkpoint folders under {api_dir}')
            return api_dir / str(step), step
        # the path may BE the api dir
        if path.name in ('dtensor_api', 'dcp_api'):
            step = get_latest_checkpoint_folder(str(path))
            if step is None:
                raise ValueError(
                    f'no numbered checkpoint folders under {path}')
            return path / str(step), step

    raise ValueError(
        f'{net_path} is not a checkpoint: expected a training run dir, '
        f'a checkpoint step dir, or a state-dict .pt file')


def load_network(net_path, device, use_ema=True, logger=None):
    """Rebuild the network and load trained weights from a checkpoint.

    The architecture comes from the ``model_args`` dict recorded in the
    checkpoint's ``training_states.pt`` (written by the trainer), so
    the network is always rebuilt exactly as the one that produced the
    checkpoint.  Weights default to the EMA state dict
    (``ema_state_dict.pt.0``); ``use_ema=False`` loads the raw model
    weights (``model_state_dict.pt``) instead.

    Returns:
        ``(net, step)``: the eval-mode network on ``device`` and the
        checkpoint's training step (None for a bare state-dict file).
    """
    logger = logger or get_logger(__name__)
    checkpoint_path, step = resolve_checkpoint(net_path)

    model_args = None
    states_path = checkpoint_path / STATES_CHECKPOINT \
        if checkpoint_path.is_dir() else None
    if states_path is not None and states_path.is_file():
        training_states = torch.load(states_path, weights_only=False,
                                     map_location='cpu')
        model_args = training_states.get('model_args')
        if model_args is None:
            raise ValueError(
                f'{states_path} carries no model_args - the checkpoint '
                'predates the architecture-recording contract and its '
                'network cannot be rebuilt automatically')
    elif checkpoint_path.is_file():
        raise ValueError(
            f'a bare state-dict file ({checkpoint_path}) carries no '
            'model_args: point --net at the checkpoint DIRECTORY the '
            'trainer wrote (it contains training_states.pt) so the '
            'network can be rebuilt from the recorded architecture')

    logger.info(f'rebuilding network from model_args: {model_args}')
    net = build_velocity_model(model_args).to(device).eval()
    num_params = sum(p.numel() for p in net.parameters())
    logger.info(f'network: {num_params} parameters')

    if checkpoint_path.is_file():
        full_sd = torch.load(checkpoint_path, weights_only=True,
                             map_location='cpu')
    else:
        candidates = sorted(checkpoint_path.glob(f'{EMA_CHECKPOINT}.*')) \
            if use_ema else []
        if use_ema:
            if not candidates:
                raise ValueError(
                    f'no EMA checkpoints ({EMA_CHECKPOINT}.N) in '
                    f'{checkpoint_path}; pass --use-model-weights to load '
                    f'the raw model weights instead')
            weight_file = candidates[0]
        else:
            weight_file = checkpoint_path / MODEL_CHECKPOINT
            if not weight_file.is_file():
                raise ValueError(
                    f'no model checkpoint ({MODEL_CHECKPOINT}) in '
                    f'{checkpoint_path}')
        logger.info(f'loading weights: {weight_file}')
        full_sd = torch.load(weight_file, weights_only=True,
                             map_location='cpu')

    missing, unexpected = net.load_state_dict(full_sd, strict=True)
    return net, step


# ---------------------------------------------------------------------------
# Tiled inference
# ---------------------------------------------------------------------------

class RandomGenerator:
    def __init__(self, seed, device):
        super().__init__()
        self.device = device
        self.generator = torch.Generator(device).manual_seed(int(seed) % (1 << 32))

    def randn(self, *shape):
        return torch.randn(shape, device=self.device, generator=self.generator)

    def randn_like(self, inp):
        return torch.randn(inp.shape, dtype=inp.dtype, layout=inp.layout, device=inp.device, generator=self.generator)


def generate_images(
    net,                                        # Velocity network: net(x_t, t, image_cond=...) -> v.
    var_name,
    var_time,
    stats_root,
    outdir,                                     # Where to save the output files.
    weights_label='ema',                        # Label used in output filenames.
    patch_overlap=64,                           # Tile overlap.
    seed=0,                                     # Random seed of the initial noise.
    device=torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'),
    **sampler_kwargs,                           # Additional arguments for flow_sampler.
):
    assert sampler_kwargs.get('guidance', 1.0) >= 1.0

    logger = get_logger(__name__)

    # CPU throughput only (no effect on results or on CUDA): PBS
    # sessions export OMP_NUM_THREADS=1, which makes torch convolutions
    # crawl; pin the thread count to the session's core allowance unless
    # the caller chose one.
    if torch.get_num_threads() == 1 and 'PBS_NCPUS' in os.environ:
        torch.set_num_threads(max(1, int(os.environ['PBS_NCPUS'])))
        logger.info(f'torch CPU threads pinned to {torch.get_num_threads()}')

    runner = make_vae_runner(channel_mode=DEFAULT_CHANNEL_MODE, verbose=True,
                             device=device)
    downsample_factor = resolve_spatial_compression()

    query_time = datetime.fromisoformat(var_time)

    training_templates = get_c2_training_pair_templates()

    file_template = None
    for tpl in training_templates:
        inp_file, inp_level, tgt_file = tpl

        inp_v_name = inp_file.split('/')[-1].split('_')[0]
        v_name = tgt_file.split('/')[-1].split('_')[0]

        if v_name == var_name:
            file_template = tpl
            break

    assert file_template is not None, f'variable {var_name} not found'

    # The pooled running statistics of the training latents (the same
    # normalisation the training dataset applies: (z - mean) / std * 0.5).
    stats = load_latent_stats(stats_root, var_name, device)

    target_shapes = get_target_shape(query_time, [file_template,])
    H, W = target_shapes[0][-2:]

    # Load the full domain ONCE (like the training worker: a per-crop
    # load would re-run the grid resize per tile and introduce tiling
    # artifacts; the full-domain fields also provide the causal
    # codec-training data of the same query time).  NaN imputation and
    # 0-fill happen at the loading site.
    data = get_training_sample(query_time, 0, 0, W, H, [file_template,])

    fields = {
        'input': data['input'][0],          # (H, W) raw ERA5 values on the target grid
        'input_orog': data['input_orog'][0],
        'input_sftlf': data['input_sftlf'][0],
        'target': data['target'][0],        # (H, W) raw BARRA2 values
    }
    target_image = fields['target']

    patch_size = 256
    patch_size = validate_patch_size(patch_size, downsample_factor)
    if patch_size > min(H, W):
        raise ValueError(
            f'patch_size {patch_size} exceeds the domain ({H}x{W}); '
            f'cannot crop a full patch')
    stride = patch_size - patch_overlap

    num_h_tiles = math.ceil((H - patch_size) / stride + 1)
    num_w_tiles = math.ceil((W - patch_size) / stride + 1)

    vae_recon = np.zeros_like(target_image)

    latent_H = math.ceil(H / downsample_factor)
    latent_W = math.ceil(W / downsample_factor)
    rnd = RandomGenerator(seed, device)
    noise = rnd.randn(1, TARGET_Z_CHANNELS, latent_H, latent_W)

    patches = {}
    patch_coords = {}
    for hh in range(num_h_tiles):
        hh_start = hh * stride
        hh_end = hh_start + patch_size

        if hh_end > H:
            diff = hh_end - H
            hh_end -= diff
            hh_start -= diff

        for ww in range(num_w_tiles):
            ww_start = ww * stride
            ww_end = ww_start + patch_size

            if ww_end > W:
                diff = ww_end - W
                ww_end -= diff
                ww_start -= diff

            with torch.inference_mode():
                # ---- encode: exactly the training worker's protocol ----
                tile_data, target_codec = encode_tile(
                    runner, fields, hh_start, hh_end, ww_start, ww_end,
                    query_time)

                z = torch.from_numpy(
                    np.ascontiguousarray(tile_data['input'][0, :, 0])
                ).to(device)[None]
                if z.shape[1] != INPUT_Z_CHANNELS:
                    raise RuntimeError(
                        f'the VAE produced {z.shape[1]} input latent '
                        f'channels, expected {INPUT_Z_CHANNELS}')
                z = (z - stats['inp_mean']) / stats['inp_std'] * 0.5

                latent_hh_start = hh_start // downsample_factor
                latent_hh_end = latent_hh_start + z.shape[-2]
                latent_ww_start = ww_start // downsample_factor
                latent_ww_end = latent_ww_start + z.shape[-1]
                noise_patch = noise[..., latent_hh_start:latent_hh_end, latent_ww_start:latent_ww_end]

                z = flow_sampler(net=net, noise=noise_patch, cond=z,
                                 **sampler_kwargs)
                z = z * stats['tgt_std'] * 2 + stats['tgt_mean']
                if z.shape[1] != TARGET_Z_CHANNELS:
                    raise RuntimeError(
                        f'the sampler produced {z.shape[1]} target latent '
                        f'channels, expected {TARGET_Z_CHANNELS}')

                # ---- decode: latent -> grey -> physical units ----
                out = decode_tile(runner, target_codec, z)
                out = torch.from_numpy(np.ascontiguousarray(out)).to(device)[None, None]

                if (hh, ww-1) in patches:
                    overlap = patch_coords[(hh, ww-1)][-1] - ww_start
                    if overlap > 0:
                        out = blend_h(patches[(hh, ww-1)], out, overlap)

                if (hh-1, ww) in patches:
                    overlap = patch_coords[(hh-1, ww)][1] - hh_start
                    if overlap > 0:
                        out = blend_v(patches[(hh-1, ww)], out, overlap)

                patches[(hh, ww)] = out
                patch_coords[(hh, ww)] = (hh_start, hh_end, ww_start, ww_end)

            log_msg = f'h={hh+1}/{num_h_tiles}, w={ww+1}/{num_w_tiles}' + \
                f', h_start={hh_start+1}, h_end={hh_end}/{H}, w_start={ww_start+1}, w_end={ww_end}/{W}'
            logger.info(log_msg)

    for (hh, ww), patch in patches.items():
        hh_start = hh * stride
        hh_end = hh_start + patch_size

        if hh_end > H:
            diff = hh_end - H
            hh_end -= diff
            hh_start -= diff

        ww_start = ww * stride
        ww_end = ww_start + patch_size

        if ww_end > W:
            diff = ww_end - W
            ww_end -= diff
            ww_start -= diff

        vae_recon[hh_start:hh_end, ww_start:ww_end] = patch[0, 0].cpu().numpy()

    # The training target latents encode RAW BARRA2 values (the
    # ERA5->BARRA2 unit-conversion coefficients are recorded as zarr
    # metadata only), so the decoded prediction is already in BARRA2
    # physical units - no unit-conversion multiply here.
    mae = np.mean(np.abs(vae_recon - target_image))
    logger.info(f'{var_name} MAE: {mae}')

    cfg_scale = sampler_kwargs.get('guidance', 1.0)

    pred_data_root = os.path.join(outdir, f'{var_time}/data')
    os.makedirs(pred_data_root, exist_ok=True)

    if inp_level is not None:
        inp_v_name = f'{inp_v_name}{inp_level}'

    pred_file_path = os.path.join(pred_data_root, f'{var_name}_preds-cfg{cfg_scale:.1f}-{weights_label}.pth')
    save_data = {
        'prediction': vae_recon,
        'time': query_time,
        'barra2_var': var_name,
        'era5_var': inp_v_name,
    }
    torch.save(save_data, pred_file_path)

    pred_plot_root = os.path.join(outdir, f'{var_time}/plots')
    os.makedirs(pred_plot_root, exist_ok=True)

    pred_plot_file_path = os.path.join(pred_plot_root, f'{var_name}_gt_vs_ldm-cfg{cfg_scale:.1f}-{weights_label}.png')
    plot(target_image, vae_recon, f'BARRA2 AUST-04 {var_name} ground truth', 'LDM prediction', pred_plot_file_path)

    inp_plot_file_path = os.path.join(pred_plot_root, f'{var_name}_gt_vs_input.png')
    plot(target_image, fields['input'], f'BARRA2 AUST-04 {var_name} ground truth', f'LDM input (ERA5 {inp_v_name})', inp_plot_file_path)


# ---------------------------------------------------------------------------
# Command line interface.
# ---------------------------------------------------------------------------

def make_parser():
    parser = argparse.ArgumentParser(
        prog="inference.py",
        description="Generate downscaled BARRA-C2 fields with a trained "
                    "flow-matching DiT (see run_inference.sh).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--net', required=True, metavar='PATH',
                        help='trained network: a training run dir (the '
                             'latest checkpoint is picked), a checkpoint '
                             'step dir, or a state-dict .pt file')
    parser.add_argument('--use-model-weights', action='store_true',
                        help='load the raw model weights instead of the '
                             'EMA weights')
    parser.add_argument('--var-name', required=True, metavar='STR',
                        help='BARRA2 variable name')
    parser.add_argument('--var-time', required=True, metavar='ISO',
                        help='BARRA2 variable time, ISO 8601')
    parser.add_argument('--outdir', required=True, metavar='DIR',
                        help='where to save the output files')
    parser.add_argument('--stats-root', required=True, metavar='DIR',
                        help='where to load the latent means and stds '
                             '(<training set>/stats)')
    parser.add_argument('--seed', type=int, default=0,
                        help='random seed of the initial noise')
    parser.add_argument('--patch-overlap', type=int, default=64,
                        help='tile overlap in pixels')
    parser.add_argument('--steps', dest='num_steps', type=int, default=32,
                        help='number of ODE solver updates')
    parser.add_argument('--solver', choices=('euler', 'heun'),
                        default='euler', help='ODE solver')
    parser.add_argument('--shift', type=float, default=1.0,
                        help='timestep grid shift (1.0 = uniform)')
    parser.add_argument('--guidance', type=float, default=1.0,
                        help='classifier-free guidance strength '
                             '(1 = no guidance)')
    parser.add_argument('--cfg-drop-channels', type=int,
                        default=QWEN_LATENT_CHANNELS,
                        help='leading conditioning channels zeroed for the '
                             'unconditional guidance leg')
    return parser


def cmdline(argv=None):
    opts = make_parser().parse_args(argv)

    logger = get_logger(__name__)
    logger.info(opts)

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    net, step = load_network(opts.net, device,
                             use_ema=not opts.use_model_weights)
    weights_label = 'ema' if not opts.use_model_weights else 'model'

    logger.info(f'output directory {opts.outdir}')
    os.makedirs(opts.outdir, exist_ok=True)

    generate_images(
        net=net,
        var_name=opts.var_name,
        var_time=opts.var_time,
        stats_root=opts.stats_root,
        outdir=opts.outdir,
        weights_label=weights_label,
        patch_overlap=opts.patch_overlap,
        seed=opts.seed,
        num_steps=opts.num_steps,
        solver=opts.solver,
        shift=opts.shift,
        guidance=opts.guidance,
        cfg_drop_channels=opts.cfg_drop_channels,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(cmdline())
