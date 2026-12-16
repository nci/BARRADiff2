"""Tests for the DiT token-packing layer.

Every test's docstring names the defect risk it mitigates. Packing is the
seam where caller data enters the DiT; index bookkeeping errors here are
silent (the model still runs, tokens are just attributed to the wrong
sample), so the assertions check *exact* index arithmetic rather than
mere shape agreement.
"""

from __future__ import annotations

import pytest
import torch

from models.dit.packing import MODES, Packed, grid_ids, pack


def _item(n: int, c: int, seed: int, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randn(n, c, generator=g)
    ids = grid_ids(1, n) if n else torch.zeros((0, 4))
    return tokens.to(device), ids.to(device)


class TestGridIds:
    def test_row_major_layout(self):
        """Defect risk: a column-major grid silently transposes RoPE
        positions - attention would mix up rows/cols while every unit test
        on square grids still passes. A non-square grid pins the order."""
        ids = grid_ids(2, 3)
        assert ids.shape == (6, 4)
        assert ids.tolist() == [
            [0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 2, 0],
            [0, 1, 0, 0], [0, 1, 1, 0], [0, 1, 2, 0],
        ]

    def test_axes_zero_except_position(self):
        """Defect risk: the stream/time axes must start at zero; a nonzero
        default would shift every mode's RoPE phases identically and be
        indistinguishable from a theta change (silent quality loss)."""
        ids = grid_ids(4, 4)
        assert torch.equal(ids[:, 0], torch.zeros(16))
        assert torch.equal(ids[:, 3], torch.zeros(16))

    def test_dtype_and_device(self):
        """Defect risk: ids must be castable positions - integer ids from
        ``arange`` are the natural grid layout (matching the reference),
        and ``pack`` must cast them to float32 for RoPE. A float64-only
        or int-only contract would silently break one of the two paths."""
        ids = grid_ids(3, 3)
        assert ids.dtype == torch.int64
        assert ids.device.type == "cpu"
        packed = pack([[(torch.randn(9, 2), ids), None]])
        assert packed.ids["image_cond"].dtype == torch.float32


class TestPack:
    def test_indices_are_exact_for_ragged_batches(self):
        """Defect risk: mode_indices is the *only* thing keeping samples
        from attending to each other and mapping outputs back to samples.
        An off-by-one here is invisible in output shape. Ragged sample
        sizes (varied token counts, some modes absent) pin the arithmetic:
        token s ranges must tile [0, N_m) exactly, in sample order."""
        items = [
            [_item(3, 2, 1), _item(5, 2, 2)],   # cond 3 tokens, image 5 tokens
            [None, _item(2, 2, 3)],             # no cond for this sample
            [_item(1, 2, 4), _item(1, 2, 5)],
        ]
        packed = pack(items)
        assert packed.num_samples == 3
        assert packed.mode_indices["image_cond"] == [(0, 3), (3, 3), (3, 4)]
        assert packed.mode_indices["image"] == [(0, 5), (5, 7), (7, 8)]
        # data arrays are the concatenations, in sample order
        assert torch.equal(
            packed.data["image"], torch.cat([items[0][1][0], items[1][1][0], items[2][1][0]])
        )
        assert torch.equal(packed.data["image_cond"], torch.cat([items[0][0][0], items[2][0][0]]))
        # ids rows move with their tokens
        assert torch.equal(packed.ids["image"][5:7], items[1][1][1])

    def test_timesteps_default_to_zero_per_token(self):
        """Defect risk: timesteps must be per-token and default to zero
        (clean data); a scalar or ones default would silently time-shift
        every un-fed mode (the conditioning stream must look clean)."""
        packed = pack([[_item(4, 2, 0), _item(6, 2, 1)]])
        for m in MODES:
            assert packed.timesteps[m].shape == packed.data[m].shape[:1]
            assert torch.all(packed.timesteps[m] == 0)

    def test_empty_mode_becomes_zero_row_tensor(self):
        """Defect risk: a mode absent from every sample must still be a
        valid (0-row) tensor with the pack's device/dtype so downstream
        slicing never KeyErrors; the DiT substitutes a phantom token."""
        packed = pack([[None, _item(4, 3, 0)]])
        assert packed.data["image_cond"].shape == (0, 0)
        assert packed.data["image_cond"].dtype == torch.float32
        assert packed.ids["image_cond"].shape == (0, 0)
        assert packed.timesteps["image_cond"].shape == (0,)
        assert packed.mode_indices["image_cond"] == [(0, 0)]

    def test_dtype_and_device_follow_first_item(self):
        """Defect risk: hard-coded float32/CPU packing would upcast float64
        training data or crash on CUDA tensors; the pack must inherit the
        caller's dtype/device so the DiT can run in either. Ids are the
        exception: they are positions and are always cast to float32."""
        tokens = torch.randn(2, 3, dtype=torch.float64)
        packed = pack([[(tokens, grid_ids(2, 1).double()), None]])
        assert packed.data["image_cond"].dtype == torch.float64
        assert packed.timesteps["image"].dtype == torch.float64
        assert packed.ids["image_cond"].dtype == torch.float32

    def test_sample_arity_is_validated(self):
        """Failure path: a 1-item sample (e.g. text removed from an old
        call site) must fail loudly, not quietly treat the image as cond."""
        with pytest.raises(ValueError, match="\\[2\\] sequence"):
            pack([[_item(2, 1, 0)]])

    def test_empty_sample_list_is_rejected(self):
        """Failure path: zero samples would produce a pack whose
        num_samples is 0 - every downstream loop silently does nothing
        (a fake green test)."""
        with pytest.raises(ValueError, match="at least one sample"):
            pack([])

    def test_all_none_pack_is_rejected(self):
        with pytest.raises(ValueError, match="at least one non-None"):
            pack([[None, None]])

    def test_token_id_count_mismatch_is_rejected(self):
        """Failure path: mismatched token/id counts would misalign RoPE
        positions with token content - plausible-looking junk instead of
        an error (see _validate_item)."""
        tokens, _ = _item(4, 2, 0)
        bad_ids = torch.zeros(3, 4)
        with pytest.raises(ValueError, match="4 tokens but 3 ids"):
            pack([[(tokens, bad_ids), None]])

    def test_non_2d_items_are_rejected(self):
        """Failure path: 3-D tokens (an unflattened image) would either
        broadcast inside the model or fail with an opaque matmul error."""
        tokens = torch.randn(2, 2, 2)
        with pytest.raises(ValueError, match="2-D"):
            pack([[(tokens, torch.zeros(4, 4)), None]])

    def test_integer_tokens_are_rejected(self):
        """Failure path: integer tokens silently change path arithmetic
        (the same validation contract as rectified_flow's data tensors)."""
        tokens = torch.ones(4, 2, dtype=torch.int64)
        with pytest.raises(ValueError, match="floating point"):
            pack([[(tokens, torch.zeros(4, 4)), None]])

    def test_boolean_ids_are_rejected(self):
        """Failure path: bool ids are numeric-typed but not positions; a
        bool grid would silently become 0/1 positions."""
        tokens = torch.randn(4, 2)
        with pytest.raises(ValueError, match="ids must be"):
            pack([[(tokens, torch.zeros(4, 4, dtype=torch.bool)), None]])

    def test_packed_is_mutable_for_inplace_timestep_fills(self):
        """Boundary path: sampling loops fill timesteps in place between
        ODE steps instead of re-packing; the dataclass must allow it."""
        packed = pack([[None, _item(4, 2, 0)]])
        packed.timesteps["image"].fill_(0.5)
        assert torch.all(packed.timesteps["image"] == 0.5)


class TestPackedDataclass:
    def test_num_samples_follows_image_mode(self):
        """Defect risk: num_samples is defined by the *image* mode (the
        output mode); if it followed another mode, a sample without image
        tokens would inflate the sample count and break the output
        scatter-back loop."""
        packed = pack([[_item(2, 1, 0), _item(2, 1, 1)], [None, _item(1, 1, 2)]])
        assert packed.num_samples == 2
        assert isinstance(packed, Packed)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_pack_on_device():
    """Defect risk: device handling must be inherited, not assumed - CUDA
    packs must carry CUDA tensors end to end (CPU-only sessions skip)."""
    tokens = torch.randn(3, 2, device="cuda")
    packed = pack([[(tokens, grid_ids(3, 1, device="cuda")), None]])
    assert packed.data["image_cond"].device.type == "cuda"
    assert packed.timesteps["image"].device.type == "cuda"
