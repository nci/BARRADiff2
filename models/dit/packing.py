"""Mode-major token packing for the image DiT.

The DiT consumes *packed* token batches. For each mode (``"image"``,
``"image_cond"``) the tokens of all samples are concatenated into one
2-D array (mode-major), and ``mode_indices[mode][s] = (start, end)``
records where sample ``s``'s tokens live inside it. Per-sample attention
uses those ranges, so samples never attend to each other even though a
pack carries an arbitrary (ragged) batch; the final layer writes
image-token outputs back in ``data["image"]`` order.

Within one sample, the shared single stream concatenates modes in
``MODES`` order (``"image"`` tokens first, then ``"image_cond"``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch
from torch import Tensor

__all__ = ["MODES", "Packed", "grid_ids", "pack"]

#: Token modes the DiT operates on (sorted; also the order the tokens of
#: one sample take inside the shared single stream).
MODES = ("image", "image_cond")


@dataclass
class Packed:
    """Mode-major token pack.

    ``data[m]``:      ``[N_m, C_m]`` tokens of mode ``m`` over all samples.
    ``ids[m]``:       ``[N_m, A]`` RoPE ids of mode ``m`` (one row per token).
    ``timesteps[m]``: ``[N_m]`` per-token diffusion timesteps of mode ``m``.
    ``mode_indices[m][s] = (start, end)``: token range of sample ``s`` inside
                      ``data[m]`` / ``ids[m]`` / ``timesteps[m]``.

    The pack is mutable on purpose: training/sampling loops fill
    ``timesteps`` (and overwrite ``data["image"]`` between ODE steps) in
    place instead of re-packing every step.
    """

    data: dict[str, Tensor]
    ids: dict[str, Tensor]
    timesteps: dict[str, Tensor]
    mode_indices: dict[str, list[tuple[int, int]]]

    @property
    def num_samples(self) -> int:
        return len(self.mode_indices["image"])


def grid_ids(height: int, width: int, device: torch.device | str = "cpu") -> Tensor:
    """Row-major RoPE ids for an ``height x width`` token grid.

    Returns ``[height*width, 4]`` with rows ``(0, row, col, 0)`` in
    row-major order. Axis 0 is free (a time/frame axis in the reference
    design); axes 1-2 carry the (row, col) position; axis 3 is the
    "stream" axis - 0 for target image tokens, while conditioning tokens
    conventionally take a distinct constant so attention can tell same-
    position tokens of the two streams apart.
    """
    rows, cols = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )
    zeros = torch.zeros_like(rows)
    return torch.stack([zeros, rows, cols, zeros], dim=-1).reshape(height * width, 4)


def _validate_item(mode: str, index: int, item: tuple[Tensor, Tensor]) -> None:
    """Loud validation of one ``(tokens, ids)`` pair.

    Defect risk mitigated: a tokens/ids row-count mismatch would silently
    misalign RoPE positions with token content (plausible-looking output,
    wrong model); a 3-D or integer *token* tensor would either broadcast
    wrongly or fail deep inside the model with an opaque message. Ids may
    be integer (they are positions; :func:`pack` casts them to float32,
    exactly like the reference pipeline).
    """
    tokens, ids = item
    if not (torch.is_tensor(tokens) and torch.is_tensor(ids)):
        raise TypeError(
            f"sample {index}: mode {mode!r} must be a (tokens, ids) pair of "
            f"tensors, got ({type(tokens).__name__}, {type(ids).__name__})."
        )
    if tokens.ndim != 2:
        raise ValueError(
            f"sample {index}: mode {mode!r} tokens must be 2-D [N, C], "
            f"got shape {tuple(tokens.shape)}."
        )
    if ids.ndim != 2:
        raise ValueError(
            f"sample {index}: mode {mode!r} ids must be 2-D [N, A], "
            f"got shape {tuple(ids.shape)}."
        )
    if tokens.shape[0] != ids.shape[0]:
        raise ValueError(
            f"sample {index}: mode {mode!r} has {tokens.shape[0]} tokens but "
            f"{ids.shape[0]} ids; every token needs exactly one RoPE id row."
        )
    if not tokens.is_floating_point():
        raise ValueError(
            f"sample {index}: mode {mode!r} tokens must be a floating point "
            f"tensor, got dtype {tokens.dtype}."
        )
    if not (ids.is_floating_point() or ids.dtype in (torch.int32, torch.int64)):
        raise ValueError(
            f"sample {index}: mode {mode!r} ids must be an integer or "
            f"floating point tensor, got dtype {ids.dtype}."
        )


def pack(samples: Sequence[Sequence[Optional[tuple[Tensor, Tensor]]]]) -> Packed:
    """Pack per-sample mode tokens into mode-major arrays.

    ``samples[s] = [image_cond_or_None, image]`` where each present item
    is a ``(tokens [N_s, C_m], ids [N_s, A])`` pair (``None`` marks the
    mode absent for that sample - it contributes an empty token range).

    Empty *modes* (absent in every sample) become zero-row tensors; the
    DiT substitutes a single never-attended phantom token for those, so
    the input projections still run. Tokens of one mode must share their
    channel count across samples (they are concatenated); ids must share
    their width (the number of RoPE axes). Ids are cast to float32 (they
    are RoPE positions, and the reference pipeline casts them the same
    way); tokens keep their dtype.

    Raises:
        ValueError: for empty sample lists, wrong sample arity, or any
            item failing :func:`_validate_item` (mismatched token/id
            counts, non-2-D items, integer tokens, non-numeric ids).
    """
    if len(samples) == 0:
        raise ValueError("pack needs at least one sample.")
    for index, sample in enumerate(samples):
        if not isinstance(sample, Sequence) or len(sample) != len(MODES):
            raise ValueError(
                f"sample {index} must be a [{len(MODES)}] sequence "
                f"[image_cond_or_None, image], got {sample!r}."
            )

    parts: dict[str, list[Tensor]] = {m: [] for m in MODES}
    id_parts: dict[str, list[Tensor]] = {m: [] for m in MODES}
    mode_indices: dict[str, list[tuple[int, int]]] = {m: [] for m in MODES}
    counts = dict.fromkeys(MODES, 0)

    first: Optional[tuple[Tensor, Tensor]] = None
    for index, sample in enumerate(samples):
        for mode, item in zip(("image_cond", "image"), sample):
            start = counts[mode]
            if item is not None:
                _validate_item(mode, index, item)
                tokens, ids = item
                parts[mode].append(tokens)
                id_parts[mode].append(ids)
                counts[mode] += tokens.shape[0]
                if first is None:
                    first = item
            mode_indices[mode].append((start, counts[mode]))

    if first is None:
        raise ValueError("a pack needs at least one non-None mode item.")
    ref_tokens, _ = first
    device, dtype = ref_tokens.device, ref_tokens.dtype

    def cat(tensors: list[Tensor], width: int, tensor_dtype: torch.dtype) -> Tensor:
        if tensors:
            return torch.cat(tensors).to(tensor_dtype)
        return torch.zeros((0, width), device=device, dtype=tensor_dtype)

    data = {
        m: cat(parts[m], parts[m][0].shape[1] if parts[m] else 0, dtype)
        for m in MODES
    }
    # ids are RoPE positions: integer ids are accepted and cast to float32
    # (the reference pipeline does the same cast inside its packer).
    ids = {
        m: cat(id_parts[m], id_parts[m][0].shape[1] if id_parts[m] else 0, torch.float32)
        for m in MODES
    }
    timesteps = {
        m: torch.zeros(data[m].shape[0], device=device, dtype=dtype) for m in MODES
    }
    return Packed(
        data=data, ids=ids, timesteps=timesteps, mode_indices=mode_indices
    )
