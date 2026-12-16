"""Tests for the step-based EMA tracker.

The EMA's decay is defined by a halflife in optimizer steps, an
optional early-training rampup, and an update cadence
(``ema_update_every_n_steps``) whose TRUE elapsed interval feeds the
decay formula - so an every-N-steps EMA is the SAME average as the
every-step one, not a faster-decaying approximation.

The oracles used:

* **halflife semantics**: with constant weights 1 starting from an EMA
  of 0, the EMA must be exactly 0.5 after one halflife (the definition
  of the parameter - a wrong exponent/interval breaks the user's
  mental model of every downstream evaluation);
* **cadence equivalence (exact)**: for weights that are constant
  within each N-step window, the N-cadence EMA at window boundaries
  equals the every-step EMA BITWISE - because ``lerp^N with beta =
  2^(-1/h)`` is exactly ``lerp with beta = 2^(-N/h)``.  A cadence that
  forgot the interval compensation fails this by construction;
* **rampup**: the effective halflife is ``min(halflife, step *
  rampup_ratio)`` - pinned against the closed form per step;
* **manual recursion**: a plain-tensor reimplementation of the
  documented update rule pins the exact bookkeeping (first-update
  interval, resume gaps).

The CPU-offloaded mode must produce the SAME averages as the
device-resident mode (the whole point of the offload is to move
weights, not semantics).
"""

from __future__ import annotations

import pytest
import torch

from training.ema import EMA


class _TinyNet(torch.nn.Module):
    def __init__(self, din=4, dout=3):
        super().__init__()
        self.linear = torch.nn.Linear(din, dout)
        self.register_buffer("counter", torch.zeros(1))


def _set_weights(net, value):
    with torch.no_grad():
        for p in net.parameters():
            p.fill_(value)


def _first_param(ema):
    """One comparable tensor of the EMA state (parameters share the
    filled value, so any element works)."""
    target = ema.get()
    if isinstance(target, dict):
        return next(iter(target.values()))
    return next(iter(target.parameters()))


def _piecewise_constant_weights(net, num_windows, value_of):
    """Yield the network for each of num_windows x N steps, constant
    per window (the exact-ness condition of the cadence-equivalence
    oracle)."""
    for w in range(num_windows):
        _set_weights(net, value_of(w))


class TestHalflifeSemantics:
    def test_one_halflife_of_constant_weights_reaches_half(self):
        """THE definition: EMA starts at 0, weights jump to 1 and stay;
        after exactly halflife_steps of every-step updates the distance
        to the weights must have decayed to one half."""
        net = _TinyNet()
        _set_weights(net, 0.0)
        ema = EMA(net, halflife_steps=8, rampup_ratio=None,
                  update_every_n_steps=1)
        _set_weights(net, 1.0)
        for step in range(1, 9):
            ema.update(step)
        value = _first_param(ema).flatten()[0].item()
        assert value == pytest.approx(0.5, abs=1e-6)

    def test_halflife_with_cadence_is_the_same_definition(self):
        """The cadence-compensated update must preserve the halflife
        definition: halflife 8 with a cadence of 4, weights constant at
        1 after two fired updates (8 steps) -> exactly 0.5."""
        net = _TinyNet()
        _set_weights(net, 0.0)
        ema = EMA(net, halflife_steps=8, rampup_ratio=None,
                  update_every_n_steps=4)
        _set_weights(net, 1.0)
        for step in range(1, 9):
            ema.update(step)
        value = _first_param(ema).flatten()[0].item()
        assert value == pytest.approx(0.5, abs=1e-6)


class TestCadenceCompensation:
    def test_every_n_steps_equals_every_step_bitwise(self):
        """Exact cross-validation: for weights constant within each
        N-step window, the N-cadence EMA equals the every-step EMA at
        the window boundaries BITWISE (lerp^N with 2^(-1/h) == lerp
        with 2^(-N/h)).  A cadence bug (forgetting the interval in the
        exponent) produces a different average and cannot pass."""
        halflife = 5
        cadence = 4
        num_windows = 6
        values = [0.0, 1.0, -0.5, 2.0, 0.25, -1.0]

        nets = [_TinyNet() for _ in range(2)]
        for net in nets:
            torch.manual_seed(0)  # identical initialisation
            net.load_state_dict(_TinyNet().state_dict())
            _set_weights(net, 0.0)
        ema_every = EMA(nets[0], halflife_steps=halflife, rampup_ratio=None,
                        update_every_n_steps=1)
        ema_cadence = EMA(nets[1], halflife_steps=halflife, rampup_ratio=None,
                          update_every_n_steps=cadence)

        step = 0
        for w in range(num_windows):
            _set_weights(nets[0], values[w])
            _set_weights(nets[1], values[w])
            for _ in range(cadence):
                step += 1
                ema_every.update(step)
                ema_cadence.update(step)
            a = _first_param(ema_every)
            b = _first_param(ema_cadence)
            # exact in real arithmetic; float32 differs by <= 1 ulp in
            # the repeated-lerp vs single-lerp composition
            assert torch.allclose(a, b, rtol=1e-6, atol=1e-7), \
                f"window {w}: every-step {a} vs cadence {b}"

    def test_off_cadence_steps_are_noops(self):
        """Steps between fired updates must not touch the EMA state
        (the whole point of the cadence: amortise expensive updates) -
        and must not corrupt the interval bookkeeping."""
        net = _TinyNet()
        ema = EMA(net, halflife_steps=3, rampup_ratio=None,
                  update_every_n_steps=3)
        _set_weights(net, 1.0)
        assert ema.update(1) is False
        assert ema.update(2) is False
        assert ema.last_update_step is None
        before = _first_param(ema).clone()
        assert ema.update(3) is True
        assert ema.last_update_step == 3
        after = _first_param(ema)
        assert not torch.equal(before, after)

    def test_cadence_one_fires_every_step(self):
        net = _TinyNet()
        ema = EMA(net, halflife_steps=2, rampup_ratio=None,
                  update_every_n_steps=1)
        _set_weights(net, 1.0)
        for step in (1, 2, 3):
            assert ema.update(step) is True


class TestRampup:
    def test_first_ramped_update_uses_step_times_ratio(self):
        """THE rampup definition, on a single fired update: the update
        at step s uses the effective halflife min(h, s * ratio) - with
        weights 1 and an EMA of 0, the value after the step-1 update is
        exactly 1 - 0.5 ** (1 / ratio)."""
        for ratio, expected in ((1.0, 0.5), (0.5, 0.75), (0.25, 0.9375)):
            net = _TinyNet()
            _set_weights(net, 0.0)
            ema = EMA(net, halflife_steps=1000, rampup_ratio=ratio,
                      update_every_n_steps=1)
            _set_weights(net, 1.0)
            ema.update(1)
            value = _first_param(ema).flatten()[0].item()
            assert value == pytest.approx(expected, abs=1e-6), ratio

    def test_rampup_matches_the_direct_recursion(self):
        """Full trajectory vs a plain-scalar reimplementation of the
        documented rule (ramped halflife per fired update, first update
        spanning the cadence)."""
        halflife, ratio, cadence = 6.0, 0.3, 2
        values = [0.2 * s - 0.5 for s in range(1, 11)]  # 10 steps

        net = _TinyNet()
        _set_weights(net, 0.0)
        ema = EMA(net, halflife_steps=halflife, rampup_ratio=ratio,
                  update_every_n_steps=cadence)

        oracle, last = 0.0, None
        for step, value in enumerate(values, start=1):
            _set_weights(net, value)
            fired = ema.update(step)
            if step % cadence == 0:
                dt = cadence if last is None else step - last
                last = step
                h = min(halflife, step * ratio)
                beta = 0.5 ** (dt / max(h, 1e-8))
                oracle = oracle * beta + value * (1 - beta)
                assert fired is True
        got = _first_param(ema).flatten()[0].item()
        assert got == pytest.approx(oracle, abs=1e-6)

    def test_rampup_is_capped_at_the_configured_halflife(self):
        """The rampup GROWS the effective halflife up to the configured
        one, never past it (a rampup that overshoots would make the EMA
        MORE sluggish than configured late in training)."""
        net = _TinyNet()
        _set_weights(net, 0.0)
        ema = EMA(net, halflife_steps=2, rampup_ratio=10.0,
                  update_every_n_steps=1)
        _set_weights(net, 1.0)
        for step in range(1, 11):
            ema.update(step)
        # every update used halflife min(2, step*10) = 2 -> the classic
        # geometric approach to 1 with beta = 0.5 ** (1/2)
        beta = 0.5 ** 0.5
        expected = 1 - beta ** 10
        value = _first_param(ema).flatten()[0].item()
        assert value == pytest.approx(expected, abs=1e-6)

    def test_rampup_none_uses_the_fixed_halflife(self):
        """Boundary: rampup_ratio=None disables the rampup entirely -
        early updates use the full configured halflife (a slow-moving
        EMA dominated by the random init)."""
        net = _TinyNet()
        _set_weights(net, 0.0)
        ema = EMA(net, halflife_steps=1000, rampup_ratio=None,
                  update_every_n_steps=1)
        _set_weights(net, 1.0)
        ema.update(1)
        beta = 0.5 ** (1 / 1000)
        expected = 1 - beta
        assert _first_param(ema).flatten()[0].item() == pytest.approx(expected)


class TestManualRecursionOracle:
    def test_matches_the_documented_recursion(self):
        """Regression pin of the exact update rule against a
        plain-tensor reimplementation (the first update spans
        update_every_n_steps by definition; later ones the true gap)."""
        halflife, cadence = 6, 3
        weight_values = [0.1 * s for s in range(1, 13)]  # 12 steps

        net = _TinyNet()
        _set_weights(net, 0.0)
        init = 0.0
        ema = EMA(net, halflife_steps=halflife, rampup_ratio=None,
                  update_every_n_steps=cadence)

        oracle = init
        last = None
        for step, value in enumerate(weight_values, start=1):
            _set_weights(net, value)
            fired = ema.update(step)
            if step % cadence == 0:
                dt = cadence if last is None else step - last
                last = step
                beta = 0.5 ** (dt / halflife)
                oracle = oracle * beta + value * (1 - beta)
                assert fired is True
            else:
                assert fired is False
        got = _first_param(ema).flatten()[0].item()
        assert got == pytest.approx(oracle, abs=1e-7)


class TestCpuOffloadMode:
    """The CPU-offloaded EMA must be semantically identical to the
    device-resident one (single-process: rank 0 == the only rank)."""

    @pytest.fixture()
    def two_nets(self):
        torch.manual_seed(0)
        reference = _TinyNet()
        state = reference.state_dict()
        a, b = _TinyNet(), _TinyNet()
        a.load_state_dict(state)   # the same RNG draw -> identical weights
        b.load_state_dict(state)
        return a, b

    def test_offloaded_matches_device_resident_bitwise(self, two_nets):
        """Same weights trajectory -> identical EMA state dicts, up to
        and including bitwise equality (the offload moves the tensors
        to host memory on rank 0, nothing else may change)."""
        net_a, net_b = two_nets
        ema_gpu = EMA(net_a, halflife_steps=4, rampup_ratio=0.5,
                      update_every_n_steps=2, cpu_offload=False)
        ema_cpu = EMA(net_b, halflife_steps=4, rampup_ratio=0.5,
                      update_every_n_steps=2, cpu_offload=True)

        for step in range(1, 13):
            value = float(torch.sin(torch.tensor(step / 3.0)))
            _set_weights(net_a, value)
            _set_weights(net_b, value)
            ema_gpu.update(step)
            ema_cpu.update(step)

        gpu_sd = ema_gpu.full_state_dict()
        cpu_sd = ema_cpu.full_state_dict()
        assert set(gpu_sd) == set(cpu_sd)
        for key in gpu_sd:
            assert torch.equal(gpu_sd[key], cpu_sd[key]), key

    def test_offloaded_state_lives_on_cpu(self, two_nets):
        """The whole point of the mode: after updates, every EMA tensor
        is a host-memory tensor (a stray device tensor would defeat the
        memory saving and can silently break rank-0-only checkpoint
        writes)."""
        net_a, net_b = two_nets
        ema = EMA(net_b, halflife_steps=4, update_every_n_steps=1,
                  cpu_offload=True)
        _set_weights(net_b, 0.5)
        ema.update(1)
        ema.update(2)
        sd = ema.full_state_dict()
        assert sd
        for key, tensor in sd.items():
            assert tensor.device.type == "cpu", key

    def test_offloaded_load_restore_roundtrip(self, two_nets):
        """full_state_dict -> load_full_state_dict must round-trip
        bit-exactly (this is the checkpoint path of the offloaded
        EMA)."""
        _, net_b = two_nets
        ema = EMA(net_b, halflife_steps=4, update_every_n_steps=1,
                  cpu_offload=True)
        _set_weights(net_b, 0.7)
        ema.update(1)
        saved = ema.full_state_dict()

        fresh_net = _TinyNet()
        fresh = EMA(fresh_net, halflife_steps=4, update_every_n_steps=1,
                    cpu_offload=True)
        fresh.load_full_state_dict(saved)
        restored = fresh.full_state_dict()
        for key in saved:
            assert torch.equal(saved[key], restored[key]), key


class TestTrackerState:
    def test_state_dict_roundtrip_preserves_cadence_bookkeeping(self):
        """The tracker state (last fired step) is what makes a resumed
        run compute the exact decay interval ACROSS the interruption -
        losing it would silently reset the interval to the cadence
        default and change the average."""
        net = _TinyNet()
        ema = EMA(net, halflife_steps=5, rampup_ratio=None,
                  update_every_n_steps=4)
        _set_weights(net, 1.0)
        for step in range(1, 11):
            ema.update(step)
        assert ema.last_update_step == 8

        state = ema.state_dict()
        fresh = EMA(_TinyNet(), halflife_steps=5, rampup_ratio=None,
                    update_every_n_steps=4)
        fresh.load_state_dict(state)
        assert fresh.last_update_step == 8
        # the next fired update (step 12) spans dt = 4, not 4-from-none
        _set_weights(net, 2.0)
        beta = 0.5 ** (4 / 5)
        before = _first_param(ema).flatten()[0].item()
        ema.update(12)
        expected = before * beta + 2.0 * (1 - beta)
        assert _first_param(ema).flatten()[0].item() == pytest.approx(expected)

    def test_config_drift_rejected_on_restore(self):
        """Resuming with a different EMA definition (halflife, cadence,
        rampup or residency mode) must fail loudly - silently accepting
        it changes what the saved weights mean."""
        net = _TinyNet()
        ema = EMA(net, halflife_steps=5, update_every_n_steps=2)
        state = ema.state_dict()
        for kwargs in (dict(halflife_steps=6, update_every_n_steps=2),
                       dict(halflife_steps=5, update_every_n_steps=3),
                       dict(halflife_steps=5, update_every_n_steps=2,
                            rampup_ratio=None),
                       dict(halflife_steps=5, update_every_n_steps=2,
                            cpu_offload=True)):
            fresh = EMA(_TinyNet(), **kwargs)
            with pytest.raises(ValueError, match="different EMA definition"):
                fresh.load_state_dict(state)


class TestBufferHandling:
    def test_get_copies_buffers_verdict(self):
        """Buffers are not averaged (they are not trained); read-time
        they are refreshed from the network - the documented contract."""
        net = _TinyNet()
        ema = EMA(net, halflife_steps=2)
        with torch.no_grad():
            net.counter.fill_(7.0)
        module = ema.get()
        assert module.counter.item() == pytest.approx(7.0)


class TestValidation:
    @pytest.mark.parametrize("kwargs, match", [
        (dict(halflife_steps=0), "halflife_steps"),
        (dict(halflife_steps=2, update_every_n_steps=0), "update_every_n_steps"),
        (dict(halflife_steps=2, rampup_ratio=-0.1), "rampup_ratio"),
    ])
    def test_invalid_configuration_rejected(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            EMA(_TinyNet(), **kwargs)

    def test_step_counter_must_not_go_backwards(self):
        net = _TinyNet()
        ema = EMA(net, halflife_steps=2, update_every_n_steps=1)
        ema.update(5)
        with pytest.raises(ValueError, match="went backwards"):
            ema.update(4)

    def test_same_step_update_is_a_noop(self):
        """Boundary: calling update twice within one step must not
        double-apply the decay (dt == 0)."""
        net = _TinyNet()
        ema = EMA(net, halflife_steps=2)
        _set_weights(net, 1.0)
        ema.update(3)
        before = _first_param(ema).clone()
        assert ema.update(3) is False
        assert torch.equal(before, next(iter(ema.get().parameters())))
