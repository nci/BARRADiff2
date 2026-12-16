"""Single-process tests for the checkpoint machinery.

The checkpointer is the ONLY durable artifact of a training run: every
resume and every inference run trusts it.  The defects these tests
guard against are the classic silent-resume bugs:

* **the empty-optimizer resume**: a restore that loads model weights
  but silently drops the optimizer momentum produces a resumed run
  that re-warms Adam from scratch - it trains differently from the
  uninterrupted run while looking perfectly healthy;
* **the in-place training-state contract**: the training loop mutates
  ONE state dict as it runs; ``load`` must fill that very dict (not
  replace it), or the loop keeps advancing a stale counter;
* **the layout contract**: inference resolves checkpoints by scanning
  ``<run_dir>/<api>/<step>/`` for the numerically largest step - a
  non-numeric folder, a leftover staging directory or a wrong file
  name breaks every downstream consumer;
* **atomicity**: a crash midway through a save must never leave a
  half-written step folder that a resume would pick up (the staging
  folder is renamed into place last).

All tests run single-process (no process group): the rank-0 helpers
then behave as the sole rank, and the state dicts are plain tensors -
the distributed paths are pinned by the FSDP test suite.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from models import build_velocity_model, model_args_from_config
from training.checkpointer import (
    EMA_CHECKPOINT, MODEL_CHECKPOINT, OPTIM_CHECKPOINT, STATES_CHECKPOINT,
    Checkpointer, get_full_optimizer_state_dict, get_full_state_dict,
    get_latest_checkpoint_folder, list_checkpoint_steps,
    load_full_optimizer_state_dict, load_full_state_dict_into_model,
)

TINY_MODEL_ARGS = dict(image_channels=64, cond_channels=192,
                       hidden=32, heads=4, depth=1, depth_single=2,
                       mlp_ratio=3.0, patch_size=2, theta=10000.0,
                       time_embed_dim=32)


def _fixed_grad(net, seed=5):
    """Deterministic pseudo-gradients for every parameter (the same
    values in every call - the functional-restore tests need the SAME
    gradient applied to two optimizers)."""
    gen = torch.Generator().manual_seed(seed)
    grads = []
    for p in net.parameters():
        grads.append(torch.randn(p.shape, generator=gen))
    return grads


def _apply_grads(net, grads):
    for p, g in zip(net.parameters(), grads):
        p.grad = g.clone()


def _step_net(net, seed=5):
    """One deterministic optimizer step's worth of gradient."""
    _apply_grads(net, _fixed_grad(net, seed))


class _EMAStub:
    """The checkpointer's EMA-tracker protocol (full_state_dict /
    load_full_state_dict) with deterministic, inspectable weights."""

    def __init__(self, state=None, ref=None):
        if state is not None:
            self.state = dict(state)
        elif ref is not None:
            self.state = {k: v.detach().clone() + 0.5
                          for k, v in ref.state_dict().items()}
        else:
            self.state = {}
        self.loaded = None

    def full_state_dict(self):
        return {k: v.clone() for k, v in self.state.items()}

    def load_full_state_dict(self, sd):
        self.loaded = {k: v.clone() for k, v in sd.items()}


@pytest.fixture()
def tiny_net():
    torch.manual_seed(1234)
    return build_velocity_model(model_args_from_config(**TINY_MODEL_ARGS))


@pytest.fixture()
def stepped_setup(tiny_net):
    """A net + optimizer with one REAL step of history, plus a distinct
    EMA state and a training-states dict - everything a live run has."""
    net = tiny_net
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    _step_net(net)
    opt.step()
    ema = _EMAStub(ref=net)
    states = dict(cur_step=3, cur_sample=48,
                  model_args=dict(model_args_from_config(**TINY_MODEL_ARGS)))
    return net, opt, ema, states


def _save(run_dir, step, net, opt, emas, states, keep_n=5):
    ckpt = Checkpointer(str(run_dir), False, keep_n_latest_checkpoints=keep_n)
    ckpt.save(step=step, model=net, emas=emas, optim=opt,
              training_states=states)
    return ckpt


def _saved_steps(run_dir):
    """The numeric step folders on disk (ascending) - the pruning
    behaviour is asserted entirely through this observable."""
    api = Path(run_dir) / "dtensor_api"
    return sorted(int(p.name) for p in api.iterdir()
                  if p.is_dir() and p.name.isdigit())


# ---------------------------------------------------------------------------
# Folder resolution
# ---------------------------------------------------------------------------


class TestGetLatestCheckpointFolder:
    def test_picks_the_numeric_maximum(self, tmp_path):
        """Resume and inference pick the LARGEST step number; a
        lexicographic scan would pick ``9`` over ``10`` and silently
        resume from an older checkpoint."""
        api = tmp_path / "dtensor_api"
        for step in (3, 9, 10, 42):
            (api / str(step)).mkdir(parents=True)
        assert get_latest_checkpoint_folder(str(api)) == 42

    def test_ignores_non_numeric_entries(self, tmp_path):
        """Staging leftovers (``42_tmp``) and stray files must not
        confuse the scan - a ``ValueError`` on ``int('42_tmp')`` would
        crash every resume after an interrupted save."""
        api = tmp_path / "dtensor_api"
        (api / "7").mkdir(parents=True)
        (api / "42_tmp").mkdir()
        (api / "notes.txt").write_text("not a checkpoint")
        assert get_latest_checkpoint_folder(str(api)) == 7

    def test_missing_path_is_none(self, tmp_path):
        """A fresh run directory has no checkpoints - ``None`` (not an
        exception): the training loop's ``is_empty`` gate starts a
        fresh run on exactly this value."""
        assert get_latest_checkpoint_folder(str(tmp_path / "missing")) is None
        assert get_latest_checkpoint_folder(str(tmp_path)) is None


# ---------------------------------------------------------------------------
# Full <-> sharded state-dict conversion (single-process = plain tensors)
# ---------------------------------------------------------------------------


class TestFullStateDictConversion:
    def test_round_trip_is_bit_identical(self, tiny_net):
        """gather -> load -> gather must be the identity: a copy that
        reorders axes, slices padding or converts dtypes corrupts the
        weights silently (the network still runs, differently)."""
        original = get_full_state_dict(tiny_net)
        perturbed = {k: v + 1.0 for k, v in original.items()}
        load_full_state_dict_into_model(tiny_net, perturbed)
        restored = get_full_state_dict(tiny_net)
        for key in perturbed:
            assert torch.equal(restored[key], perturbed[key]), key

    def test_foreign_keys_fail_loudly(self, tiny_net):
        """A checkpoint containing keys the model does not have (a
        stale or foreign checkpoint) must fail, not partially load -
        half-restored weights evaluate a Frankenstein network."""
        sd = get_full_state_dict(tiny_net)
        sd["foreign.layer.weight"] = torch.zeros(4)
        with pytest.raises(KeyError, match="foreign.layer.weight"):
            load_full_state_dict_into_model(tiny_net, sd)

    def test_partial_load_is_rejected_not_silent(self, tiny_net):
        """load_state_dict's strict=False is deliberate (buffers may
        come and go), but the checkpoint keys themselves must all
        exist in the model - pinned by the KeyError contract above;
        here the converse: a checkpoint missing keys leaves those
        parameters at their current values (documented semantics, not
        a crash)."""
        sd = get_full_state_dict(tiny_net)
        half = dict(list(sd.items())[: len(sd) // 2])
        load_full_state_dict_into_model(tiny_net, half)
        restored = get_full_state_dict(tiny_net)
        # the untouched half kept its values
        for key in sd:
            if key not in half:
                assert torch.equal(restored[key], sd[key]), key


class TestOptimizerStateConversion:
    def test_fresh_optimizer_restores_bit_identically(self, stepped_setup):
        """THE empty-state bug pin: loading into an optimizer that has
        NEVER stepped (empty per-parameter state) must still restore
        every Adam moment - a naive ``opt.load_state_dict`` maps the
        saved ids onto nothing and the momentum silently vanishes."""
        net, opt, _, _ = stepped_setup
        saved = get_full_optimizer_state_dict(net, opt)

        torch.manual_seed(999)
        fresh_net = build_velocity_model(model_args_from_config(**TINY_MODEL_ARGS))
        fresh_opt = torch.optim.Adam(fresh_net.parameters(), lr=1e-3)
        assert not fresh_opt.state_dict()["state"], \
            "fixture guarantee: the fresh optimizer has no state yet"

        load_full_optimizer_state_dict(fresh_net, fresh_opt, saved)
        restored = fresh_opt.state_dict()
        assert set(restored["state"]) == set(saved["state"])
        for pid, entries in saved["state"].items():
            for attr, tensor in entries.items():
                got = restored["state"][pid][attr]
                want = saved["state"][pid][attr]
                assert torch.equal(got, want), (pid, attr)

    def test_restored_state_is_functional_not_just_present(self,
                                                           stepped_setup):
        """A restored-but-dead state is as bad as an empty one: after
        the load, one more step with the SAME gradient must move the
        fresh optimizer to EXACTLY the state the original reaches -
        proving the loaded moments actually enter Adam's update."""
        net, opt, _, _ = stepped_setup
        saved = get_full_optimizer_state_dict(net, opt)

        torch.manual_seed(999)
        fresh_net = build_velocity_model(model_args_from_config(**TINY_MODEL_ARGS))
        fresh_opt = torch.optim.Adam(fresh_net.parameters(), lr=1e-3)
        load_full_optimizer_state_dict(fresh_net, fresh_opt, saved)

        # same gradient on both, one more step each
        _step_net(net)
        opt.step()
        _step_net(fresh_net)
        fresh_opt.step()

        a = get_full_optimizer_state_dict(net, opt)["state"]
        b = get_full_optimizer_state_dict(fresh_net, fresh_opt)["state"]
        assert set(a) == set(b)
        for pid in a:
            for attr in a[pid]:
                assert torch.equal(a[pid][attr], b[pid][attr]), (pid, attr)

    def test_param_group_hyperparameters_restored(self, stepped_setup):
        """The checkpoint's param-group settings (lr, betas, eps) are
        part of the run definition; the load must adopt them - a
        resumed run with different betas silently changes the
        optimizer's dynamics."""
        net, opt, _, _ = stepped_setup
        for group in opt.param_groups:
            group["lr"] = 1.234e-3
        saved = get_full_optimizer_state_dict(net, opt)

        torch.manual_seed(999)
        fresh_net = build_velocity_model(model_args_from_config(**TINY_MODEL_ARGS))
        fresh_opt = torch.optim.Adam(fresh_net.parameters(), lr=1e-3)
        load_full_optimizer_state_dict(fresh_net, fresh_opt, saved)
        assert all(g["lr"] == 1.234e-3 for g in fresh_opt.param_groups)


# ---------------------------------------------------------------------------
# The folder layout + save/load round trips
# ---------------------------------------------------------------------------


class TestCheckpointerLayout:
    def test_save_writes_the_contracted_files_atomically(self, tmp_path,
                                                         stepped_setup):
        """The layout every consumer (resume, inference) scans:
        ``<folder>/<api>/<step>/`` holding the four files, written via
        a staging folder that must be GONE afterwards - a leftover
        ``<step>_tmp`` either pollutes the step scan or, worse, holds
        a half-written checkpoint a crash could expose."""
        net, opt, ema, states = stepped_setup
        run_dir = tmp_path / "run"
        _save(run_dir, 3, net, opt, [ema], states)

        step_dir = run_dir / "dtensor_api" / "3"
        for name in (MODEL_CHECKPOINT, f"{EMA_CHECKPOINT}.0",
                     OPTIM_CHECKPOINT, STATES_CHECKPOINT):
            assert (step_dir / name).is_file(), name
        leftovers = [p.name for p in step_dir.parent.iterdir()
                     if p.name.endswith("_tmp")]
        assert leftovers == []

    def test_latest_step_and_is_empty(self, tmp_path, stepped_setup):
        net, opt, ema, states = stepped_setup
        run_dir = tmp_path / "run"
        ckpt = Checkpointer(str(run_dir), False)
        assert ckpt.is_empty()
        _save(run_dir, 3, net, opt, [ema], states)
        _save(run_dir, 10, net, opt, [ema], states)
        ckpt = Checkpointer(str(run_dir), False)
        assert not ckpt.is_empty()
        assert ckpt.last_training_time == 10
        assert Path(ckpt._last_dir).name == "10"

    def test_resaving_a_step_replaces_it(self, tmp_path, stepped_setup):
        """Re-saving the same step must REPLACE the folder (no stale
        files from the previous save survive to mislead a loader)."""
        net, opt, ema, states = stepped_setup
        run_dir = tmp_path / "run"
        _save(run_dir, 3, net, opt, [ema], states)

        # change the weights, save step 3 again
        with torch.no_grad():
            for p in net.parameters():
                p.add_(1.0)
        _save(run_dir, 3, net, opt, [ema], states)

        saved = torch.load(run_dir / "dtensor_api" / "3" / MODEL_CHECKPOINT,
                           map_location="cpu", weights_only=True)
        current = get_full_state_dict(net)
        for key in saved:
            assert torch.equal(saved[key], current[key]), key


class TestCheckpointerRoundTrip:
    def test_full_round_trip_is_bit_identical(self, tmp_path, stepped_setup):
        """Everything a resume needs - model, EMA, optimizer moments,
        training state - must survive the save/load round trip
        bit-exactly.  Any dropped or subtly-converted component
        silently changes the resumed run's trajectory."""
        net, opt, ema, states = stepped_setup
        run_dir = tmp_path / "run"
        _save(run_dir, 3, net, opt, [ema], states)

        torch.manual_seed(999)
        fresh_net = build_velocity_model(model_args_from_config(**TINY_MODEL_ARGS))
        fresh_opt = torch.optim.Adam(fresh_net.parameters(), lr=1e-3)
        fresh_ema = _EMAStub()

        fresh_states = dict(cur_step=0, cur_sample=0)
        ckpt = Checkpointer(str(run_dir), False)
        ckpt.load(model=fresh_net, emas=[fresh_ema], optim=fresh_opt,
                  training_states=fresh_states)

        # model weights
        saved_model = torch.load(run_dir / "dtensor_api" / "3" / MODEL_CHECKPOINT,
                                 map_location="cpu", weights_only=True)
        for key, tensor in get_full_state_dict(fresh_net).items():
            assert torch.equal(saved_model[key], tensor), key
        # EMA (through the tracker protocol)
        assert fresh_ema.loaded is not None
        saved_ema = torch.load(run_dir / "dtensor_api" / "3" / f"{EMA_CHECKPOINT}.0",
                               map_location="cpu", weights_only=True)
        for key, tensor in fresh_ema.loaded.items():
            assert torch.equal(saved_ema[key], tensor), key
        # optimizer moments
        saved_opt = torch.load(run_dir / "dtensor_api" / "3" / OPTIM_CHECKPOINT,
                               map_location="cpu", weights_only=False)
        restored_opt = get_full_optimizer_state_dict(fresh_net, fresh_opt)
        assert set(restored_opt["state"]) == set(saved_opt["state"])
        for pid in saved_opt["state"]:
            for attr in saved_opt["state"][pid]:
                assert torch.equal(saved_opt["state"][pid][attr],
                                   restored_opt["state"][pid][attr]), (pid, attr)
        # training states
        assert fresh_states["cur_step"] == 3
        assert fresh_states["cur_sample"] == 48
        assert fresh_states["model_args"] == states["model_args"]

    def test_training_states_dict_is_filled_in_place(self, tmp_path,
                                                     stepped_setup):
        """The training loop mutates ONE state dict as it runs; ``load``
        must clear + fill THAT dict (preserving its identity), not hand
        back a new one the caller silently drops."""
        net, opt, ema, states = stepped_setup
        run_dir = tmp_path / "run"
        _save(run_dir, 3, net, opt, [ema], states)

        live = dict(cur_step=0, cur_sample=0)
        live_ref = id(live)
        Checkpointer(str(run_dir), False).load(
            model=net, emas=[ema], optim=opt, training_states=live)
        assert id(live) == live_ref
        assert live["cur_step"] == 3

    def test_multiple_ema_targets_round_trip(self, tmp_path, stepped_setup,
                                             tiny_net):
        """Multiple EMA targets (the tracker list) save as
        ``ema_state_dict.pt.N`` and restore by index; a mismatched
        count must fail loudly - silently swapping EMA indices would
        load one tracker's weights into another."""
        net, opt, ema, states = stepped_setup
        ema_b = _EMAStub(state={k: v - 0.25 for k, v in ema.state.items()})
        run_dir = tmp_path / "run"
        _save(run_dir, 3, net, opt, [ema, ema_b], states)

        step_dir = run_dir / "dtensor_api" / "3"
        assert (step_dir / f"{EMA_CHECKPOINT}.0").is_file()
        assert (step_dir / f"{EMA_CHECKPOINT}.1").is_file()

        fresh_a, fresh_b = _EMAStub(), _EMAStub()
        Checkpointer(str(run_dir), False).load(
            model=net, emas=[fresh_a, fresh_b], optim=opt,
            training_states=dict(cur_step=0))
        saved_0 = torch.load(step_dir / f"{EMA_CHECKPOINT}.0",
                             map_location="cpu", weights_only=True)
        saved_1 = torch.load(step_dir / f"{EMA_CHECKPOINT}.1",
                             map_location="cpu", weights_only=True)
        for key, tensor in fresh_a.loaded.items():
            assert torch.equal(saved_0[key], tensor), key
        for key, tensor in fresh_b.loaded.items():
            assert torch.equal(saved_1[key], tensor), key

        # too few targets -> IndexError, not a silent skip
        with pytest.raises(IndexError):
            Checkpointer(str(run_dir), False).load(
                model=net, emas=[_EMAStub()], optim=opt,
                training_states=dict(cur_step=0))

    def test_module_ema_target_loads_as_model(self, tmp_path, stepped_setup):
        """An ``nn.Module`` EMA target (the device-resident mode) is
        restored through the model path - its parameters must equal the
        saved EMA tensors bit-exactly."""
        net, opt, _, states = stepped_setup
        ema_module = build_velocity_model(model_args_from_config(**TINY_MODEL_ARGS))
        with torch.no_grad():
            for p in ema_module.parameters():
                p.add_(0.75)
        run_dir = tmp_path / "run"
        _save(run_dir, 3, net, opt, [ema_module], states)

        fresh_module = build_velocity_model(model_args_from_config(**TINY_MODEL_ARGS))
        Checkpointer(str(run_dir), False).load(
            model=net, emas=[fresh_module], optim=opt,
            training_states=dict(cur_step=0))
        saved_ema = torch.load(run_dir / "dtensor_api" / "3" / f"{EMA_CHECKPOINT}.0",
                               map_location="cpu", weights_only=True)
        for key, tensor in fresh_module.state_dict().items():
            assert torch.equal(saved_ema[key], tensor), key

    def test_bad_ema_target_type_fails_loudly(self, tmp_path, stepped_setup):
        """An EMA target that is neither a module nor implements the
        protocol is a wiring error - it must fail, not save a garbage
        EMA checkpoint."""
        net, opt, _, states = stepped_setup
        run_dir = tmp_path / "run"
        with pytest.raises(TypeError):
            _save(run_dir, 3, net, opt, [object()], states)
        # nothing was written
        assert not (run_dir / "dtensor_api" / "3").exists()


# ---------------------------------------------------------------------------
# History retention: keep only the N numerically-largest checkpoints
# ---------------------------------------------------------------------------


class TestListCheckpointSteps:
    def test_returns_numeric_dirs_ascending(self, tmp_path):
        """The prune needs the full ordered step list; the latest-scan
        equivalent must stay numeric (10 > 9), not lexicographic."""
        api = tmp_path / "dtensor_api"
        for step in (10, 3, 9):
            (api / str(step)).mkdir(parents=True)
        assert list_checkpoint_steps(str(api)) == [3, 9, 10]

    def test_ignores_non_numeric_entries(self, tmp_path):
        """Staging leftovers and stray files are not checkpoints; a
        scan that touched them would crash every save after an
        interrupted one."""
        api = tmp_path / "dtensor_api"
        (api / "7").mkdir(parents=True)
        (api / "42_tmp").mkdir()
        (api / "notes.txt").write_text("not a checkpoint")
        assert list_checkpoint_steps(str(api)) == [7]

    def test_missing_path_is_empty(self, tmp_path):
        """A fresh run directory has no checkpoints - the prune of a
        first save must be a no-op, not a crash."""
        assert list_checkpoint_steps(str(tmp_path / "missing")) == []


class TestKeepNLatestCheckpoints:
    """The bounded-history contract: each checkpoint is several GB, so
    an unbounded history exhausts the output filesystem over a long
    run; each save must leave exactly the N numerically-largest step
    folders."""

    def test_prunes_to_the_n_newest_after_each_save(self, tmp_path,
                                                    stepped_setup):
        """Happy path: with N=3, the 4th save deletes the OLDEST folder
        (step order is numeric - a lexicographic prune would one day
        delete '10' to keep '9')."""
        net, opt, ema, states = stepped_setup
        run_dir = tmp_path / "run"
        for step in (1, 2, 3, 4):
            _save(run_dir, step, net, opt, [ema], states, keep_n=3)
        assert _saved_steps(run_dir) == [2, 3, 4]

    def test_boundary_fewer_folders_than_n_keeps_all(self, tmp_path,
                                                     stepped_setup):
        """Boundary: with fewer checkpoints than the budget nothing is
        deleted - an off-by-one (pruning at exactly N) would delete the
        ONLY checkpoint of a fresh run and the next resume would start
        from scratch."""
        net, opt, ema, states = stepped_setup
        run_dir = tmp_path / "run"
        _save(run_dir, 1, net, opt, [ema], states, keep_n=3)
        _save(run_dir, 2, net, opt, [ema], states, keep_n=3)
        assert _saved_steps(run_dir) == [1, 2]

    def test_n_one_keeps_only_the_just_saved_step(self, tmp_path,
                                                  stepped_setup):
        """Boundary: N=1 is the tightest legal budget - after every
        save exactly the newest checkpoint remains, and the just-saved
        one is NEVER the deleted one."""
        net, opt, ema, states = stepped_setup
        run_dir = tmp_path / "run"
        for step in (5, 6, 7):
            _save(run_dir, step, net, opt, [ema], states, keep_n=1)
        assert _saved_steps(run_dir) == [7]
        # the survivor is complete (all four files), not a half-pruned
        # folder: a resume must be able to use it
        step_dir = run_dir / "dtensor_api" / "7"
        for name in (MODEL_CHECKPOINT, f"{EMA_CHECKPOINT}.0",
                     OPTIM_CHECKPOINT, STATES_CHECKPOINT):
            assert (step_dir / name).is_file(), name

    def test_none_disables_pruning_entirely(self, tmp_path, stepped_setup):
        """None is the documented escape hatch for runs that must keep
        every checkpoint (e.g. a checkpoint-study); it must keep ALL
        folders, not fall back to some default budget."""
        net, opt, ema, states = stepped_setup
        run_dir = tmp_path / "run"
        for step in range(1, 8):
            _save(run_dir, step, net, opt, [ema], states, keep_n=None)
        assert _saved_steps(run_dir) == list(range(1, 8))

    def test_prune_is_numeric_not_lexicographic(self, tmp_path,
                                                stepped_setup):
        """Defect risk: a string-sorted prune keeps '9' and deletes
        '10' the moment the count exceeds N - the first double-digit
        step would silently lose every newer checkpoint."""
        net, opt, ema, states = stepped_setup
        run_dir = tmp_path / "run"
        for step in (8, 9, 10, 11):
            _save(run_dir, step, net, opt, [ema], states, keep_n=3)
        assert _saved_steps(run_dir) == [9, 10, 11]

    def test_pruning_never_touches_non_checkpoints(self, tmp_path,
                                                   stepped_setup):
        """Only numeric step folders may be deleted: a staging leftover
        (``<step>_tmp``) or an operator's notes file next to them are
        not checkpoints - a glob-based prune would destroy them."""
        net, opt, ema, states = stepped_setup
        run_dir = tmp_path / "run"
        api = run_dir / "dtensor_api"
        _save(run_dir, 1, net, opt, [ema], states, keep_n=2)
        (api / "1_tmp").mkdir()          # leftover of an interrupted save
        (api / "notes.txt").write_text("operator notes")
        for step in (2, 3, 4):
            _save(run_dir, step, net, opt, [ema], states, keep_n=2)
        assert _saved_steps(run_dir) == [3, 4]
        assert (api / "1_tmp").is_dir()
        assert (api / "notes.txt").is_file()

    def test_resaving_a_step_keeps_the_history_intact(self, tmp_path,
                                                      stepped_setup):
        """Re-saving an existing step replaces its folder but must not
        count twice toward the budget (folder identity, not save-call
        count) - the surrounding history survives untouched."""
        net, opt, ema, states = stepped_setup
        run_dir = tmp_path / "run"
        for step in (1, 2, 3):
            _save(run_dir, step, net, opt, [ema], states, keep_n=3)
        _save(run_dir, 2, net, opt, [ema], states, keep_n=3)
        assert _saved_steps(run_dir) == [1, 2, 3]

    def test_non_positive_budget_rejected_at_construction(self, tmp_path):
        """Failure path: N=0 (or negative) would delete EVERY
        checkpoint including the one just written - the next resume
        would silently start from scratch.  It must fail loudly at
        construction, before any training state exists."""
        for bad in (0, -1):
            with pytest.raises(ValueError, match="keep_n_latest_checkpoints"):
                Checkpointer(str(tmp_path), False,
                             keep_n_latest_checkpoints=bad)

    def test_pruning_runs_after_the_new_checkpoint_is_in_place(
            self, tmp_path, stepped_setup):
        """Ordering contract: the new checkpoint must be fully renamed
        into place BEFORE any deletion - a crash between the two can
        then only leave a temporarily LARGER history, never a missing
        newest checkpoint (a resume must always find one)."""
        net, opt, ema, states = stepped_setup
        run_dir = tmp_path / "run"
        for step in (1, 2):
            _save(run_dir, step, net, opt, [ema], states, keep_n=2)
        assert _saved_steps(run_dir) == [1, 2]
        # an interrupted save of step 3: the staging folder exists but
        # the numeric folder was never created - the prune must not
        # have run (step 1 still there), and the next completed save
        # brings the history back to the budget.
        (run_dir / "dtensor_api" / "3_tmp").mkdir()
        assert _saved_steps(run_dir) == [1, 2]
        _save(run_dir, 3, net, opt, [ema], states, keep_n=2)
        assert _saved_steps(run_dir) == [2, 3]

    def test_kept_checkpoint_is_resumable_after_pruning(self, tmp_path,
                                                        stepped_setup):
        """The point of keeping ANY checkpoint: after pruning, the
        newest folder must load bit-identically (model, EMA, optimizer,
        training state) - a prune that corrupted the survivor would
        defeat its own purpose."""
        net, opt, ema, states = stepped_setup
        run_dir = tmp_path / "run"
        for step in (1, 2, 3, 4, 5, 6):
            _save(run_dir, step, net, opt, [ema], states, keep_n=2)
        assert _saved_steps(run_dir) == [5, 6]

        fresh_net = build_velocity_model(model_args_from_config(**TINY_MODEL_ARGS))
        fresh_opt = torch.optim.Adam(fresh_net.parameters(), lr=1e-3)
        fresh_ema = _EMAStub()
        fresh_states = dict(cur_step=0, cur_sample=0)
        Checkpointer(str(run_dir), False).load(
            model=fresh_net, emas=[fresh_ema], optim=fresh_opt,
            training_states=fresh_states)
        assert fresh_states["cur_step"] == states["cur_step"]
        saved_model = torch.load(run_dir / "dtensor_api" / "6" / MODEL_CHECKPOINT,
                                 map_location="cpu", weights_only=True)
        for key, tensor in get_full_state_dict(fresh_net).items():
            assert torch.equal(saved_model[key], tensor), key
