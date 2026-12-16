"""Tests for the CUDA SDPA backend selection in ``models/dit/dit.py``.

``packed_attention`` originally hard-coded ``SDPBackend.CUDNN_ATTENTION``
on CUDA tensors.  The cuDNN fused-attention kernels only exist for
sm80+ GPUs; on older cards (e.g. the V100/sm70 the pilot training runs
on) EVERY forward aborted with
``RuntimeError: No available kernel. Aborting execution.`` - a total
launch blocker probed directly on the pilot hardware: only
EFFICIENT_ATTENTION and MATH are usable there, for both float32 and
float16 inputs.

The fix requests the backends as a PRIORITY list
``[CUDNN, FLASH, EFFICIENT, MATH]`` via
``sdpa_kernel(..., set_priority=True)``: the fastest available kernel
wins and the always-implemented MATH backend is the tail, so the call
can no longer abort on any CUDA device.  Two auxiliary contracts make
that work and are pinned here as well:

* ``sdpa_kernel`` is a *generator-based* context manager - ONE instance
  cannot be entered twice (re-entry dies, probed: the second ``__enter__``
  raises before yielding).  The ragged per-sample attention loop enters
  one context PER SAMPLE, so :func:`models.dit.dit._sdp_context` must
  hand out a FRESH context manager on every call; caching one instance
  would break every multi-sample ragged batch.
* CPU tensors keep the plain MATH backend (the deterministic reference
  path; the numerics of every CPU test and oracle depend on it).

Defect risks mitigated:

* **hard-coded backend aborts on unsupported hardware** - the original
  bug; the CUDA execution tests fail with exactly that RuntimeError if
  someone reverts to a single hard-coded backend on an sm70 GPU;
* **a priority list without a runnable tail** - dropping MATH from the
  list re-creates the same abort one GPU generation later; pinned by a
  structural assertion that runs on any machine;
* **context-manager reuse** - pinned by the freshness tests;
* **silently different attention numerics on CUDA** - the CUDA results
  are compared against the CPU MATH oracle for both the uniform fast
  path and the ragged loop path, in float32 and float16.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend

from models.dit import dit as dit_module
from models.dit.dit import _CUDA_SDP_PRIORITY, _sdp_context, packed_attention

CUDA = pytest.mark.skipif(not torch.cuda.is_available(),
                          reason="no CUDA device in this session")


# ---------------------------------------------------------------------------
# Structural contracts (run on any machine)
# ---------------------------------------------------------------------------

class TestPriorityListStructure:
    def test_priority_list_orders_fused_first_and_maths_last(self):
        """Defect risk: the list exists so the FASTEST usable kernel wins
        while the call can never abort.  cuDNN/flash (the fused kernels)
        must come first - inverting the order would silently run the slow
        MATH path on datacentre GPUs that support the fused ones - and
        MATH must be LAST: it is the only backend implemented for every
        dtype/device, so without it the list re-creates the original
        'No available kernel' abort on any GPU where the fused kernels
        are missing (exactly the sm70 launch blocker)."""
        assert _CUDA_SDP_PRIORITY == [
            SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH,
        ]

    def test_context_managers_are_fresh_per_call(self):
        """Defect risk: ``sdpa_kernel`` is generator-based - one instance
        cannot be entered twice.  The ragged attention loop enters one
        context PER SAMPLE, so ``_sdp_context`` must build a fresh
        context manager on every call; hoisting a single instance out of
        the loop (an obvious-looking 'optimisation') breaks every
        multi-sample ragged batch.  Pinned: two calls give two distinct,
        independently-enterable contexts."""
        q = torch.randn(1, 2, 4, 8)
        ctx_a, ctx_b = _sdp_context(q), _sdp_context(q)
        assert ctx_a is not ctx_b
        with ctx_a, ctx_b:  # both must be enterable at the same time
            pass
        # and a single context must NOT be re-enterable - the behaviour
        # the per-call freshness works around
        ctx = _sdp_context(q)
        with ctx:
            pass
        with pytest.raises(Exception):
            with ctx:
                pass

    def test_cpu_tensors_get_the_math_backend_only(self, monkeypatch):
        """Defect risk: CPU numerics are the reference every oracle test
        compares against; a CPU 'priority' list that could dispatch to a
        different kernel would make CPU results device- or
        version-dependent.  ``_sdp_context`` must restrict CPU tensors
        to exactly the MATH backend."""
        calls = []
        real = dit_module.sdpa_kernel

        def spy(backends, **kwargs):
            calls.append((backends, kwargs))
            return real(backends, **kwargs)

        monkeypatch.setattr(dit_module, "sdpa_kernel", spy)
        q, k, v = (torch.randn(1, 2, 8, 8) for _ in range(3))
        packed_attention(q, k, v, [(0, 4), (4, 8)])
        assert len(calls) == 1
        backends, kwargs = calls[0]
        assert backends is SDPBackend.MATH
        assert not kwargs.get("set_priority", False)


# ---------------------------------------------------------------------------
# CUDA execution (the actual sm70 fallback behaviour)
# ---------------------------------------------------------------------------

@CUDA
class TestCudaBackendSelection:
    def test_cuda_tensors_get_the_priority_list(self, monkeypatch):
        """Defect risk: the fix's whole point is that the CUDA call asks
        for the priority list with ``set_priority=True`` (fallback
        allowed).  A regression to ``sdpa_kernel(SDPBackend.CUDNN_ATTENTION)``
        - a single hard backend - is exactly the original launch blocker
        and is caught here on an sm70 GPU before any numerics check."""
        calls = []
        real = dit_module.sdpa_kernel

        def spy(backends, **kwargs):
            calls.append((list(backends), kwargs))
            return real(backends, **kwargs)

        monkeypatch.setattr(dit_module, "sdpa_kernel", spy)
        q, k, v = (torch.randn(1, 2, 8, 8, device="cuda") for _ in range(3))
        packed_attention(q, k, v, [(0, 4), (4, 8)])
        assert len(calls) == 1
        backends, kwargs = calls[0]
        assert backends == _CUDA_SDP_PRIORITY
        assert kwargs.get("set_priority") is True

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
    def test_uniform_bounds_run_on_cuda_and_match_the_cpu_oracle(self, dtype):
        """THE regression test for the original bug: on sm70 the
        hard-coded cuDNN backend aborts every forward with
        'No available kernel'; with the priority list the uniform fast
        path must RUN and produce the same attention as the CPU MATH
        oracle (a backend that silently changed the math - e.g. a
        wrong reshape inside the batched fast path under a fused kernel
        - fails the oracle comparison).  float16 is parametrised because
        the pilot trains under fp16 autocast, where q/k/v arrive as
        half tensors."""
        g = torch.Generator().manual_seed(0)
        q, k, v = (torch.randn(1, 4, 12, 16, generator=g).to(
            device="cuda", dtype=dtype) for _ in range(3))
        bounds = [(0, 4), (4, 8), (8, 12)]
        out = packed_attention(q, k, v, bounds)
        ref = packed_attention(q.cpu().float(), k.cpu().float(),
                               v.cpu().float(), bounds)
        assert out.shape == (12, 4 * 16)
        torch.testing.assert_close(out.cpu().float(), ref, rtol=2e-3,
                                   atol=2e-3)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
    def test_ragged_bounds_run_on_cuda_and_match_the_cpu_oracle(self, dtype):
        """The per-sample loop path (ragged packs, empty slices) enters a
        FRESH sdpa context per sample - this must run on hardware where
        the two first-priority backends are unavailable (one context per
        sample, each falling back individually) and match the oracle.
        Defect risk: any context caching/reuse explodes here, and an
        empty slice must be skipped, not attended."""
        g = torch.Generator().manual_seed(1)
        q, k, v = (torch.randn(1, 2, 9, 8, generator=g).to(
            device="cuda", dtype=dtype) for _ in range(3))
        bounds = [(0, 0), (0, 3), (3, 9)]  # sample 0 contributes no tokens
        out = packed_attention(q, k, v, bounds)
        ref = packed_attention(q.cpu().float(), k.cpu().float(),
                               v.cpu().float(), bounds)
        torch.testing.assert_close(out.cpu().float(), ref, rtol=2e-3,
                                   atol=2e-3)

    def test_ragged_loop_enters_one_context_per_nonempty_sample(
            self, monkeypatch):
        """Defect risk: the loop path must build one context per
        non-empty sample (generator context managers cannot be re-
        entered); counting the dispatched contexts pins the wiring.  A
        shared-context 'optimisation' fails this AND the execution test
        above."""
        calls = []
        real = dit_module.sdpa_kernel

        def spy(backends, **kwargs):
            calls.append(backends)
            return real(backends, **kwargs)

        monkeypatch.setattr(dit_module, "sdpa_kernel", spy)
        q, k, v = (torch.randn(1, 2, 12, 8, device="cuda") for _ in range(3))
        bounds = [(0, 2), (2, 2), (2, 7), (7, 12)]  # 3 non-empty samples
        packed_attention(q, k, v, bounds)
        assert len(calls) == 3

    def test_gradients_flow_through_the_cuda_paths(self):
        """Defect risk: a backend switch that detached the graph (or a
        write-into-zeros slice pattern the chosen kernel mishandles)
        would silently zero the attention gradients and the model would
        never learn to attend - shapes would all stay valid."""
        for bounds in ([(0, 2), (2, 4)], [(0, 0), (0, 3), (3, 9)]):
            length = bounds[-1][1]
            q = torch.randn(1, 2, length, 8, device="cuda",
                            requires_grad=True)
            k = torch.randn(1, 2, length, 8, device="cuda",
                            requires_grad=True)
            v = torch.randn(1, 2, length, 8, device="cuda",
                            requires_grad=True)
            out = packed_attention(q, k, v, bounds)
            out.sum().backward()
            assert q.grad is not None and q.grad.abs().sum() > 0, bounds
            assert v.grad is not None and v.grad.abs().sum() > 0, bounds


@CUDA
class TestCudaDitForward:
    def test_full_dit_forward_backward_runs_on_cuda(self):
        """The fix must hold through the whole model, not just the raw
        attention helper: a full ImageVelocityModel forward/backward on
        CUDA (the pilot's forward path) must run and produce finite
        gradients.  On sm70 this is the minimal reproduction of the
        original launch blocker at model granularity."""
        from models import build_velocity_model, model_args_from_config
        from training.rectified_flow import (FlowMatchingLoss,
                                             UniformTimeSampler)

        torch.manual_seed(1234)
        args = model_args_from_config(
            image_channels=64, cond_channels=192, hidden=64, heads=8,
            depth=2, depth_single=2, mlp_ratio=3.0, patch_size=2,
            theta=10000.0, time_embed_dim=64)
        net = build_velocity_model(args).cuda()
        # the zero-init net's upstream parameters are cut off from the
        # loss gradient at step 0 - perturb to re-open every path
        gen = torch.Generator().manual_seed(777)
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn(p.shape, generator=gen).to(p.device) * 0.05)
        loss_fn = FlowMatchingLoss(time_sampler=UniformTimeSampler(),
                                   reduction="mean")
        x0 = torch.randn(2, 64, 4, 4, device="cuda")
        cond = torch.randn(2, 192, 4, 4, device="cuda")
        loss = loss_fn(net, x0, model_kwargs=dict(image_cond=cond))
        loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in net.parameters())
        nonzero = sum(1 for p in net.parameters()
                      if p.grad.abs().sum() > 0)
        assert nonzero > 10, "gradient paths must reach upstream weights"
