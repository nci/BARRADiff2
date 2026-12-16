"""Minimal, dependency-free reader for ``.safetensors`` files.

The pretrained Qwen-Image-2.1 VAE checkpoint is a ``.safetensors`` file.  To
keep this package dependent on PyTorch only (no HuggingFace libraries), this
module implements just enough of the safetensors *file format* to load it:

* The first 8 bytes are a little-endian ``uint64`` holding the byte length
  ``N`` of the JSON header.
* The next ``N`` bytes are a UTF-8 JSON object mapping tensor names to
  ``{"dtype": <str>, "shape": [<int>, ...], "data_offsets": [<begin>, <end>]}``.
  Offsets are relative to the byte immediately after the header.  The special
  key ``__metadata__`` holds arbitrary file-level metadata and is skipped.
* The remainder of the file is a dense, contiguous buffer of tensor bytes.

Reference: https://huggingface.co/docs/safetensors/en/index (format spec).

Only reading is implemented (writing is not needed to consume a pretrained
checkpoint).  The reader validates the structural invariants of the format
(monotone, non-overlapping offsets; byte spans consistent with dtype/shape;
buffer fully covered) so that corrupted or truncated files fail with precise
errors instead of silently producing garbage tensors.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch

# safetensors dtype name -> torch dtype.  Optional dtypes are resolved lazily
# so the module also imports on torch builds lacking (e.g.) float8 support.
_DTYPE_NAMES: dict[str, str] = {
    "BOOL": "bool",
    "U8": "uint8",
    "I8": "int8",
    "I16": "int16",
    "I32": "int32",
    "I64": "int64",
    "U16": "uint16",
    "U32": "uint32",
    "U64": "uint64",
    "F16": "float16",
    "BF16": "bfloat16",
    "F32": "float32",
    "F64": "float64",
    "F8_E4M3": "float8_e4m3fn",
    "F8_E5M2": "float8_e5m2",
}

_HEADER_LENGTH_BYTES = 8
_MAX_HEADER_LENGTH = 100 * 1024 * 1024  # 100 MiB: real headers are a few KiB.


def _torch_dtype(name: str) -> torch.dtype:
    """Map a safetensors dtype name to a torch dtype.

    Raises:
        ValueError: If the dtype name is not part of the safetensors spec or
            is not supported by the installed torch build.
    """
    torch_name = _DTYPE_NAMES.get(name)
    if torch_name is None:
        raise ValueError(f"Unsupported safetensors dtype: {name!r}")
    dtype = getattr(torch, torch_name, None)
    if dtype is None:
        raise ValueError(
            f"safetensors dtype {name!r} maps to torch.{torch_name}, which is not "
            f"available in torch {torch.__version__}"
        )
    return dtype


def _numel(shape: list[int]) -> int:
    n = 1
    for dim in shape:
        if dim < 0:
            raise ValueError(f"Tensor shapes must be non-negative, got {shape}")
        n *= dim
    return n


def read_safetensors_header(path: str | os.PathLike) -> dict[str, Any]:
    """Read and return the parsed JSON header of a safetensors file.

    The ``__metadata__`` entry is preserved; tensor entries map to dicts with
    ``dtype``, ``shape`` and ``data_offsets`` keys.

    Raises:
        FileNotFoundError: If ``path`` does not exist or is not a file.
        ValueError: If the file is too small, the header length is implausible,
            the header is not valid JSON, or a tensor entry is malformed.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Safetensors file not found: {path}")
    file_size = path.stat().st_size
    if file_size < _HEADER_LENGTH_BYTES:
        raise ValueError(
            f"File {path} is only {file_size} bytes; a safetensors file starts with an 8-byte header length"
        )
    with open(path, "rb") as f:
        raw_len = f.read(_HEADER_LENGTH_BYTES)
        header_len = int.from_bytes(raw_len, byteorder="little")
        if header_len <= 0:
            raise ValueError(f"File {path}: header length must be positive, got {header_len}")
        if header_len > _MAX_HEADER_LENGTH:
            raise ValueError(
                f"File {path}: declared header length {header_len} exceeds the "
                f"{_MAX_HEADER_LENGTH} byte sanity limit; not a safetensors file?"
            )
        if _HEADER_LENGTH_BYTES + header_len > file_size:
            raise ValueError(
                f"File {path}: declared header length {header_len} exceeds the remaining "
                f"{file_size - _HEADER_LENGTH_BYTES} bytes; the file is truncated or corrupt"
            )
        raw_header = f.read(header_len)
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"File {path}: the safetensors header is not valid UTF-8 JSON: {e}") from e
    if not isinstance(header, dict):
        raise ValueError(f"File {path}: the safetensors header must be a JSON object")
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict) or not {"dtype", "shape", "data_offsets"} <= set(entry):
            raise ValueError(
                f"File {path}: header entry for tensor {name!r} must be an object with "
                f"'dtype', 'shape' and 'data_offsets' keys, got: {entry!r}"
            )
    return header


def read_safetensors_file(
    path: str | os.PathLike, *, device: str | torch.device = "cpu"
) -> dict[str, torch.Tensor]:
    """Load all tensors from a safetensors file into (CPU) torch tensors.

    Each tensor's byte span is read exactly once and wrapped zero-copy into a
    fresh ``bytearray`` buffer, so the returned tensors never alias the file
    or each other.

    Args:
        path: Path to the ``.safetensors`` file.
        device: Optional target device for the returned tensors (default
            ``"cpu"``).  Cross-device copies are performed eagerly.

    Returns:
        Mapping of tensor name to ``torch.Tensor`` with the shapes and dtypes
        declared in the header.  The ``__metadata__`` entry is skipped.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file is structurally invalid (bad header, unknown
            dtype, offsets inconsistent with shape/dtype, overlapping or
            out-of-bounds data spans, or a truncated data section).
    """
    path = Path(path)
    header = read_safetensors_header(path)
    file_size = path.stat().st_size

    # Re-open the file once and keep the handle for all data reads.
    with open(path, "rb") as f:
        header_len = int.from_bytes(f.read(_HEADER_LENGTH_BYTES), byteorder="little")
        f.read(header_len)  # skip the (already parsed) header bytes
        data_start = _HEADER_LENGTH_BYTES + header_len
        data_size = file_size - data_start

        spans: list[tuple[int, int, str]] = []
        tensors: dict[str, torch.Tensor] = {}
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            dtype = _torch_dtype(entry["dtype"])
            shape = [int(d) for d in entry["shape"]]
            begin, end = (int(v) for v in entry["data_offsets"])
            nbytes = end - begin
            expected = _numel(shape) * dtype.itemsize
            if not (0 <= begin <= end):
                raise ValueError(
                    f"File {path}: tensor {name!r} has invalid data_offsets [{begin}, {end}]"
                )
            if end > data_size:
                raise ValueError(
                    f"File {path}: tensor {name!r} ends at byte {end} but the data section "
                    f"holds only {data_size} bytes; the file is truncated or corrupt"
                )
            if nbytes != expected:
                raise ValueError(
                    f"File {path}: tensor {name!r} with dtype {entry['dtype']} and shape "
                    f"{shape} needs {expected} bytes but its data span is {nbytes} bytes"
                )
            spans.append((begin, end, name))

            f.seek(data_start + begin)
            raw = f.read(nbytes)
            if len(raw) != nbytes:
                raise ValueError(f"File {path}: unexpected EOF while reading tensor {name!r}")
            if nbytes == 0:
                tensor = torch.empty(shape, dtype=dtype)
            else:
                # `bytearray` gives a writable buffer so `frombuffer` does not
                # warn; the array is a fresh per-tensor copy, so aliasing the
                # buffer's memory is safe.
                tensor = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(shape)
            tensors[name] = tensor.to(device)

        # Structural invariant: data spans must not overlap.
        ordered = sorted(spans)
        for (prev_begin, prev_end, prev_name), (next_begin, _, next_name) in zip(ordered, ordered[1:]):
            if next_begin < prev_end:
                raise ValueError(
                    f"File {path}: data spans of tensors {prev_name!r} and {next_name!r} overlap"
                )

    return tensors
