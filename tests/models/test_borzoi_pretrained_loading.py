"""Verified pretrained Borzoi loading on tiny real artifacts.

Each artifact is a ``config.json`` + ``model.safetensors`` written from a real (tiny)
``borzoi_pytorch.Borzoi`` with distinctive tensor values, in the published ``johahi`` layout
(``human_head.*`` / ``mouse_head.*``) or RegRex's native ``_heads.<species>.*``.
The production loader reads it; the tests compare the saved tensors with the live module,
compute a prediction independently from the saved head, and check that absent species fail
before any head runs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import lightning as L
import pytest
import torch
import torch.nn.functional as F
from borzoi_pytorch import Borzoi
from borzoi_pytorch.config_borzoi import BorzoiConfig
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from regrex.models._borzoi_loading import build_module
from regrex.models._model_state import tensor_digest
from regrex.models.base import BaseModel
from regrex.models.borzoi import BorzoiWrapper
from regrex.models.head_adapters import BorzoiAdapter
from regrex.training.run_metadata import RunMetadata, pretrained_starts

TINY = {"dim": 32, "depth": 1, "heads": 1, "bins_to_return": 7, "return_center_bins_only": True}
INPUT_LENGTH = 8192  # 256 bins at 32 bp; the artifact's crop keeps the central 7
HEADS = {"human": 3, "mouse": 2}


def _tiny_state(heads: dict[str, int], seed: int = 0) -> dict[str, torch.Tensor]:
    """A full state dict for a tiny Borzoi with these heads, every value distinct from init."""
    torch.manual_seed(seed)
    module = build_module(BorzoiConfig(**TINY), heads)
    generator = torch.Generator().manual_seed(seed + 100)
    state = {}
    for key, value in module.state_dict().items():
        if not value.is_floating_point():
            state[key] = torch.full_like(value, 7)  # num_batches_tracked
        elif "running_var" in key:
            state[key] = torch.rand(value.shape, generator=generator) + 0.5
        else:
            state[key] = torch.randn(value.shape, generator=generator) * 0.1
    return state


def _legacy(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename ``_heads.<species>.*`` to the published ``<species>_head.*``."""
    renamed = {}
    for key, value in state.items():
        if key.startswith("_heads."):
            species, _, name = key[len("_heads.") :].partition(".")
            key = f"{species}_head.{name}"
        renamed[key] = value
    return renamed


def _write_artifact(directory: Path, saved: dict[str, torch.Tensor], **config) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    save_file({key: value.contiguous() for key, value in saved.items()}, str(directory / "model.safetensors"))
    (directory / "config.json").write_text(json.dumps({"model_type": "borzoi", **TINY, **config}))
    return directory


def _write_targets(directory: Path, heads: dict[str, int]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for species, tracks in heads.items():
        rows = [f"{i}\t{species[:1]}{i}+\tTRACK:{species} {i}" for i in range(tracks)]
        (directory / f"targets_{species}.txt").write_text("\tidentifier\tdescription\n" + "\n".join(rows) + "\n")
    return directory


@pytest.fixture
def targets(tmp_path) -> Path:
    return _write_targets(tmp_path / "targets", HEADS)


def _load(path: Path, targets: Path, **kwargs) -> BorzoiWrapper:
    return BorzoiWrapper.from_pretrained(str(path), targets_dir=targets, input_length=INPUT_LENGTH, **kwargs)


def _human_only(tmp_path: Path, *, legacy: bool = True, **config) -> tuple[Path, dict[str, torch.Tensor]]:
    state = _tiny_state({"human": HEADS["human"]})
    saved = _legacy(state) if legacy else state
    return _write_artifact(tmp_path / "artifact", saved, **({"enable_mouse_head": False} | config)), state


def _onehot(batch: int = 1, seed: int = 0) -> torch.Tensor:
    indices = torch.randint(0, 4, (batch, INPUT_LENGTH), generator=torch.Generator().manual_seed(seed))
    return F.one_hot(indices, 4).float()


class TestVerifiedLoad:
    @pytest.mark.parametrize("legacy", [True, False], ids=["legacy-human_head", "native-_heads"])
    def test_every_saved_tensor_is_the_live_tensor(self, tmp_path, targets, legacy):
        path, state = _human_only(tmp_path, legacy=legacy)
        wrapper = _load(path, targets)

        live = wrapper.model.state_dict()
        assert set(live) == set(state)  # no spare head, nothing missing
        for key, saved in state.items():
            assert torch.equal(live[key], saved), key
        assert wrapper.output_heads == {"human": 3}
        assert list(wrapper.model._heads) == ["human"]
        assert wrapper.target_names == {"human": [f"TRACK_human_{i}__h{i}+" for i in range(3)]}

        record = wrapper.pretrained_load
        assert record is not None and record["audit"] == "verified"
        assert record["artifact"] == {
            "source": "local",
            "path": str(path.resolve()),
            "weights_file": "model.safetensors",
            "weights_sha256": hashlib.sha256((path / "model.safetensors").read_bytes()).hexdigest(),
            "config_sha256": hashlib.sha256((path / "config.json").read_bytes()).hexdigest(),
        }
        assert record["dependency"]["package"] == "borzoi-pytorch"
        assert record["verified_tensors"] == len(state)
        assert record["trunk"]["tensors"] == len(state) - 2  # everything but the head's weight and bias
        assert record["renamed_keys"] == (
            {"human_head.weight": "_heads.human.weight", "human_head.bias": "_heads.human.bias"} if legacy else {}
        )
        assert record["heads"] == {
            "human": {
                "tracks": 3,
                "module": "model._heads.human",
                "class": "torch.nn.modules.conv.Conv1d",
                "tensors": {
                    "model._heads.human.weight": tensor_digest(state["_heads.human.weight"]),
                    "model._heads.human.bias": tensor_digest(state["_heads.human.bias"]),
                },
            }
        }

    def test_non_persistent_buffers_come_from_the_config(self, tmp_path, targets):
        """``positions`` is not saved; the loaded module holds exactly what a fresh build derives."""
        path, state = _human_only(tmp_path)
        wrapper = _load(path, targets)
        persistent = set(wrapper.model.state_dict())
        derived = {name: b for name, b in wrapper.model.named_buffers() if name not in persistent}
        assert derived and set(derived) <= {n for n, _ in wrapper.model.named_buffers() if n.endswith(".positions")}
        fresh = dict(build_module(BorzoiConfig(**TINY), {"human": 3}).named_buffers())
        assert all(torch.equal(buffer, fresh[name]) for name, buffer in derived.items())

    def test_prediction_uses_the_saved_head(self, tmp_path, targets):
        """Independent expectation: the live trunk's embedding through the saved head tensors."""
        path, state = _human_only(tmp_path)
        wrapper = _load(path, targets).eval()
        x = _onehot(2)
        with torch.no_grad():
            predictions = wrapper(x)
            embedding = wrapper.model.final_joined_convs(wrapper.model.get_embs_after_crop(x.transpose(1, 2)))
        expected = F.softplus(F.conv1d(embedding, state["_heads.human.weight"], state["_heads.human.bias"]))
        assert set(predictions) == {"human"}
        assert predictions["human"].shape == (2, 7, 3)
        torch.testing.assert_close(predictions["human"], expected.transpose(1, 2), rtol=0, atol=0)

    def test_upstream_loader_silently_initializes_a_missing_tensor(self, tmp_path):
        """Why the loader exists: the transformers loader only warns about a tensor the artifact lacks."""
        upstream_tiny = {key: value for key, value in TINY.items() if key != "bins_to_return"}
        Borzoi.from_hparams(**upstream_tiny).save_pretrained(tmp_path / "a")  # human_head.* (7611 tracks)
        saved = load_file(str(tmp_path / "a" / "model.safetensors"))
        missing = "transformer.0.0.fn.1.to_q.weight"
        del saved[missing]
        save_file(saved, str(tmp_path / "a" / "model.safetensors"))
        Borzoi.from_pretrained(str(tmp_path / "a"))  # no error: the tensor stays randomly initialized
        with pytest.raises(ValueError, match=f"missing \\['{missing}'\\]"):
            BorzoiWrapper.from_pretrained(str(tmp_path / "a"), input_length=INPUT_LENGTH)

    def test_mouse_only_artifact(self, tmp_path, targets):
        state = _tiny_state({"mouse": HEADS["mouse"]})
        path = _write_artifact(tmp_path / "mouse", _legacy(state), enable_human_head=False, enable_mouse_head=True)
        wrapper = _load(path, targets)
        assert wrapper.output_heads == {"mouse": 2} and set(wrapper.target_names) == {"mouse"}
        assert torch.equal(wrapper.model._heads.mouse.weight, state["_heads.mouse.weight"])
        with pytest.raises(ValueError, match="Species 'human' not in model outputs. Available: \\['mouse'\\]"):
            wrapper.forward_onehot(_onehot(), species="human")

    def test_native_two_head_artifact_keeps_both_verified_heads(self, tmp_path, targets):
        state = _tiny_state(HEADS)
        wrapper = _load(_write_artifact(tmp_path / "both", state, output_heads=HEADS), targets)
        assert wrapper.output_heads == HEADS and set(wrapper.pretrained_load["heads"]) == {"human", "mouse"}
        with torch.no_grad():
            assert set(wrapper(_onehot())) == {"human", "mouse"}


class TestRejectedArtifacts:
    def _expect(self, path: Path, targets: Path, error: type[Exception], match: str) -> None:
        with pytest.raises(error, match=match):
            _load(path, targets)

    def test_legacy_and_native_names_for_one_head(self, tmp_path, targets):
        state = _tiny_state({"human": 3})
        saved = {**state, "human_head.weight": state["_heads.human.weight"].clone()}
        self._expect(_write_artifact(tmp_path / "a", saved), targets, ValueError, "both '_heads.human.weight' and")

    def test_missing_trunk_tensor(self, tmp_path, targets):
        saved = _legacy(_tiny_state({"human": 3}))
        del saved["transformer.0.0.fn.1.to_q.weight"]
        self._expect(_write_artifact(tmp_path / "a", saved), targets, ValueError, r"missing \['transformer.0.0.fn")

    def test_missing_persistent_buffer(self, tmp_path, targets):
        saved = _legacy(_tiny_state({"human": 3}))
        del saved["res_tower.0.norm.running_var"]
        self._expect(_write_artifact(tmp_path / "a", saved), targets, ValueError, "missing.*running_var")

    def test_head_without_bias(self, tmp_path, targets):
        saved = _legacy(_tiny_state({"human": 3}))
        del saved["human_head.bias"]
        self._expect(_write_artifact(tmp_path / "a", saved), targets, ValueError, r"exactly \['weight', 'bias'\]")

    def test_unexpected_key(self, tmp_path, targets):
        saved = {**_legacy(_tiny_state({"human": 3})), "rat_head.weight": torch.zeros(1)}
        self._expect(_write_artifact(tmp_path / "a", saved), targets, ValueError, r"unexpected \['rat_head.weight'\]")

    def test_trunk_shape_mismatch(self, tmp_path, targets):
        saved = _legacy(_tiny_state({"human": 3}))
        saved["unet1.1.conv_layer.weight"] = torch.zeros(16, 1280, 5)
        self._expect(_write_artifact(tmp_path / "a", saved), targets, ValueError, "mismatched.*unet1.1.conv_layer")

    def test_head_shape_mismatch(self, tmp_path, targets):
        saved = _legacy(_tiny_state({"human": 3}))
        saved["human_head.bias"] = torch.zeros(4)
        self._expect(_write_artifact(tmp_path / "a", saved), targets, ValueError, r"weight \(3, 1920, 1\) and bias")

    def test_no_head(self, tmp_path, targets):
        saved = {k: v for k, v in _legacy(_tiny_state({"human": 3})).items() if not k.startswith("human_head")}
        self._expect(_write_artifact(tmp_path / "a", saved), targets, ValueError, "holds no prediction head")

    def test_config_declares_a_head_without_tensors(self, tmp_path, targets):
        path, _ = _human_only(tmp_path, output_heads=HEADS)
        self._expect(path, targets, ValueError, "config output_heads .* do not match the saved heads")

    def test_enabled_flag_without_tensors(self, tmp_path, targets):
        path, _ = _human_only(tmp_path, enable_mouse_head=True)
        self._expect(path, targets, ValueError, "enable_mouse_head=True but the saved heads are \\['human'\\]")

    def test_target_names_must_match_the_head_width(self, tmp_path):
        path, _ = _human_only(tmp_path)
        self._expect(path, _write_targets(tmp_path / "t", {"human": 4}), ValueError, "names 4 targets .* 3 tracks")

    def test_a_verified_head_needs_target_names(self, tmp_path):
        path, _ = _human_only(tmp_path)
        self._expect(path, _write_targets(tmp_path / "t", {"mouse": 2}), FileNotFoundError, "'human' head")

    def test_local_directory_takes_no_revision(self, tmp_path, targets):
        path, _ = _human_only(tmp_path)
        with pytest.raises(ValueError, match="applies to a Hub repo"):
            _load(path, targets, revision="main")

    def test_missing_safetensors(self, tmp_path, targets):
        path, _ = _human_only(tmp_path)
        (path / "model.safetensors").unlink()
        self._expect(path, targets, FileNotFoundError, "has no model.safetensors")


class TestAbsentSpecies:
    """A request for a head the artifact does not hold fails before any head runs."""

    @pytest.fixture
    def counted(self, tmp_path, targets):
        path, _ = _human_only(tmp_path)
        wrapper = _load(path, targets).eval()
        calls = []
        wrapper.model.conv_dna.register_forward_hook(lambda *_: calls.append(1))
        return wrapper, calls

    def test_forward_onehot(self, counted):
        wrapper, calls = counted
        with pytest.raises(ValueError, match="Species 'mouse' not in model outputs. Available: \\['human'\\]"):
            wrapper.forward_onehot(_onehot(), species="mouse")
        with pytest.raises(ValueError, match="requires 'species'"):
            wrapper.forward_onehot(_onehot())
        assert calls == []

    def test_predict_on_sequence(self, counted):
        wrapper, calls = counted
        with pytest.raises(ValueError, match="Species 'mouse' not in model outputs"):
            wrapper.predict_on_sequence(_onehot(), metadata={}, species="mouse")
        assert calls == []

    def test_integer_forward_returns_only_verified_heads(self, counted):
        wrapper, calls = counted
        with torch.no_grad():
            out = wrapper(torch.randint(0, 4, (1, INPUT_LENGTH)))
        assert set(out) == {"human"} and calls == [1]

    def test_dict_consumers_and_adapter_reject_mouse(self, counted):
        from regrex.interpretation.tangermeme.wrappers import TangermemeWrapper

        wrapper, _ = counted
        with pytest.raises(ValueError, match="Species 'mouse' not in model outputs. Available: \\['human'\\]"):
            TangermemeWrapper(wrapper, species="mouse")(_onehot().transpose(1, 2))  # tangermeme's (B, 4, L)
        with pytest.raises(ValueError, match="Species 'mouse' not found in Borzoi model heads"):
            BorzoiAdapter(wrapper, num_tracks=2, species="mouse")

    def test_verified_head_keeps_input_gradients(self, counted):
        wrapper, _ = counted
        x = _onehot().requires_grad_(True)
        wrapper.forward_onehot(x, species="human").sum().backward()
        assert x.grad is not None and x.grad.abs().sum() > 0


class TestScratchSingleHead:
    """A scratch single-head model ("head", no species identity) ignores ``species``, like Enformer.

    The inference/interpretation configs default to ``species: human``; a scratch-trained
    Borzoi must keep running with them. No pretrained claim is made for it.
    """

    def test_species_is_ignored_and_no_pretrained_claim(self):
        from regrex.models.borzoi import create_borzoi

        wrapper = create_borzoi(["a", "b"], input_length=INPUT_LENGTH, output_bins=7, dim=32, depth=1, heads=1).eval()
        assert wrapper.output_heads == {"head": 2} and wrapper.pretrained_load is None
        x = _onehot()
        with torch.no_grad():
            default = wrapper.forward_onehot(x)
            assert default.shape == (1, 7, 2)
            for species in ("human", "mouse"):
                assert torch.equal(wrapper.forward_onehot(x, species=species), default)


class TestHubResolution:
    """Hub ids resolve through ``snapshot_download``; the snapshot directory names the commit."""

    COMMIT = "0123456789abcdef0123456789abcdef01234567"

    def _snapshot(self, tmp_path) -> Path:
        state = _legacy(_tiny_state({"human": 3}))
        return _write_artifact(tmp_path / "snapshots" / self.COMMIT, state, enable_mouse_head=False)

    def test_requested_revision_reaches_the_download_and_the_record(self, tmp_path, targets):
        snapshot = self._snapshot(tmp_path)
        with patch("huggingface_hub.snapshot_download", return_value=str(snapshot)) as download:
            wrapper = BorzoiWrapper.from_pretrained(
                "org/borzoi", targets_dir=targets, input_length=INPUT_LENGTH, revision="v1", token="secret-token"
            )
        assert download.call_args.args == ("org/borzoi",)
        assert download.call_args.kwargs["revision"] == "v1" and download.call_args.kwargs["token"] == "secret-token"
        artifact = wrapper.pretrained_load["artifact"]
        assert artifact["repo_id"] == "org/borzoi"
        assert artifact["requested_revision"] == "v1" and artifact["resolved_revision"] == self.COMMIT
        assert "secret-token" not in json.dumps(wrapper.pretrained_load)

    def test_registry_revision_reaches_the_loader(self, tmp_path, monkeypatch):
        from regrex.models import load_model

        monkeypatch.setattr("regrex.models.borzoi.load_pretrained_target_names", lambda _file: ["a", "b", "c"])
        registry = tmp_path / "registry.yaml"
        registry.write_text(
            "mine:\n  source: pretrained\n  architecture: borzoi\n  path: org/borzoi\n  revision: v2\n"
            "  description: test\n"
        )
        with patch("huggingface_hub.snapshot_download", return_value=str(self._snapshot(tmp_path))) as download:
            model = load_model("mine", registry_path=registry, device="cpu")
        assert download.call_args.kwargs["revision"] == "v2"
        assert model.pretrained_load["artifact"]["requested_revision"] == "v2"

    def test_zoo_name_loads_the_pinned_revision(self, tmp_path, monkeypatch):
        """The public zoo route used by Python and the CLI reaches the verified loader at the pin."""
        from regrex.models import load_model

        monkeypatch.setattr("regrex.models.borzoi.load_pretrained_target_names", lambda _file: ["a", "b", "c"])
        snapshot = self._snapshot(tmp_path)
        with patch("huggingface_hub.snapshot_download", return_value=str(snapshot)) as download:
            model = load_model("borzoi-pretrained", device="cpu")
        assert download.call_args.kwargs["revision"] == "521db103372769581b8d1d616e6a3b496da490c5"
        assert isinstance(model, BorzoiWrapper) and model.output_heads == {"human": 3}
        assert model.pretrained_load["artifact"]["resolved_revision"] == self.COMMIT


class TestRunProvenance:
    def test_pretrained_starts_marks_replaced_heads(self, tmp_path, targets):
        path, _ = _human_only(tmp_path)
        wrapper = _load(path, targets)
        [start] = pretrained_starts(wrapper)
        assert start["module"] == "" and start["heads"]["human"]["as_loaded"] is True
        assert start["trunk"]["as_loaded"] is True
        adapter = BorzoiAdapter(wrapper, num_tracks=2)
        [start] = pretrained_starts(adapter)
        assert start["module"] == "base_model" and start["heads"]["human"]["as_loaded"] is False
        assert start["trunk"]["as_loaded"] is True  # the adapter changed only the head
        # A custom head_factory head holds other keys under the head namespace; the trunk is untouched.
        _, other = _human_only(tmp_path / "other")
        custom = _load(_write_artifact(tmp_path / "custom", _legacy(other), enable_mouse_head=False), targets)
        mlp = BorzoiAdapter(
            custom,
            num_tracks=2,
            head_factory=lambda channels, tracks: torch.nn.Sequential(
                torch.nn.Conv1d(channels, 4, 1), torch.nn.ReLU(), torch.nn.Conv1d(4, tracks, 1)
            ),
        )
        [start] = pretrained_starts(mlp)
        assert start["trunk"]["as_loaded"] is True and start["heads"]["human"]["as_loaded"] is False
        with torch.no_grad():
            wrapper.model.unet1[1].conv_layer.weight.add_(1.0)  # e.g. weights restored from a checkpoint
        [start] = pretrained_starts(adapter)
        assert start["trunk"]["as_loaded"] is False
        assert start["artifact"] == wrapper.pretrained_load["artifact"]
        assert pretrained_starts(BorzoiWrapper(output_heads={"human": 2}, output_bins=7, **TINY_WRAPPER)) == []

    def test_finetune_save_and_reload(self, tmp_path, targets):
        """Writer to reader: the run records what it started from; the reload claims nothing more."""
        from regrex.models.checkpoint_utils import load_lightning_checkpoint
        from regrex.models.lightning_module import BaseLightningModule

        path, state = _human_only(tmp_path)
        pretrained = {
            "_target_": "regrex.models.borzoi.BorzoiWrapper.from_pretrained",
            "model_name": str(path),
            "targets_dir": str(targets),
            "input_length": INPUT_LENGTH,
        }
        module = BaseLightningModule(
            mode="single-species",
            species="human",
            target_names=["A", "B"],
            model_config={},
            optimizer_config={"_target_": "torch.optim.Adam"},
            scheduler_config={"_target_": "torch.optim.lr_scheduler.StepLR", "step_size": 10},
            loss_fn_config={"_target_": "torch.nn.MSELoss"},
            learning_rate=1e-3,
            train_metrics_config=[],
            val_metrics_config=[],
            finetuning_config={
                "pretrained_model": pretrained,
                "adapter": {"_target_": "regrex.models.head_adapters.BorzoiAdapter"},
                "freezing": None,  # train the trunk too, so the resumed trunk is not the artifact's
            },
            input_length=INPUT_LENGTH,
        )
        loader = DataLoader(
            [
                {
                    "seq": torch.randint(0, 4, (INPUT_LENGTH,)),
                    "target": torch.ones(7, 2),
                    "content_mask": torch.ones(INPUT_LENGTH, dtype=torch.bool),
                }
            ],
            batch_size=1,
        )
        metadata = RunMetadata(OmegaConf.create({"seed": 0}))
        trainer = L.Trainer(
            accelerator="cpu",
            devices=1,
            max_epochs=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            callbacks=[metadata],
        )
        trainer.fit(module, train_dataloaders=loader)
        checkpoint = tmp_path / "last.ckpt"
        trainer.save_checkpoint(checkpoint)

        [start] = metadata.block["provenance"]["pretrained"]
        assert start["module"] == "model.base_model"
        assert start["heads"]["human"]["as_loaded"] is False  # the adapter's new head
        assert start["trunk"]["as_loaded"] is True
        assert (
            start["artifact"]["weights_sha256"] == hashlib.sha256((path / "model.safetensors").read_bytes()).hexdigest()
        )

        reloaded = load_lightning_checkpoint(checkpoint)
        assert all(m.pretrained_load is None for m in reloaded.modules() if isinstance(m, BaseModel))
        assert reloaded.run_metadata["provenance"]["pretrained"] == [start]
        trained = module.model.state_dict()
        assert all(torch.equal(value, trained[key]) for key, value in reloaded.state_dict().items())
        # The reload holds the run's trunk and head, not the artifact's.
        live = reloaded.state_dict()
        assert not torch.equal(live["base_model.model.unet1.1.conv_layer.weight"], state["unet1.1.conv_layer.weight"])
        assert live["base_model.model._heads.human.weight"].shape == (2, 1920, 1)

        # Full-state resume: the artifact is loaded again as a scaffold, then Lightning restores
        # the run's weights before fit start; the record must not vouch for them.
        resumed = BaseLightningModule(**module.hparams)
        resumed_metadata = RunMetadata(OmegaConf.create({"seed": 0}))
        resume = L.Trainer(
            accelerator="cpu",
            devices=1,
            max_epochs=2,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            callbacks=[resumed_metadata],
        )
        resume.fit(resumed, train_dataloaders=loader, ckpt_path=str(checkpoint))
        [start] = resumed_metadata.block["provenance"]["pretrained"]
        assert start["trunk"]["as_loaded"] is False and start["heads"]["human"]["as_loaded"] is False

    def test_adopted_checkpoint_drops_the_load_record(self, tmp_path, monkeypatch):
        """After a run restores its best checkpoint, the Model's module is a checkpoint-loaded one."""
        from regrex._config import _ConfigContext
        from regrex.models._model_state import _ModelState

        monkeypatch.setattr("regrex.models.borzoi.load_pretrained_target_names", lambda _file: ["a", "b", "c"])
        snapshot = TestHubResolution()._snapshot(tmp_path)
        with patch("huggingface_hub.snapshot_download", return_value=str(snapshot)):
            state = _ModelState.from_checkpoint("borzoi-pretrained", checkpoint_source="auto", context=_ConfigContext())
        assert state.module().pretrained_load is not None
        best = tmp_path / "best.ckpt"
        best.write_bytes(b"")
        state.adopt_checkpoint(best, metadata=None)
        assert state.module().pretrained_load is None


TINY_WRAPPER = {"dim": 32, "depth": 1, "heads": 1, "input_length": INPUT_LENGTH}


def test_saved_values_are_not_the_initialization(tmp_path):
    """Guard for the identity checks above: a fresh module never holds the saved values."""
    state = _tiny_state({"human": 3})
    fresh = build_module(BorzoiConfig(**TINY), {"human": 3}).state_dict()
    assert not any(torch.equal(fresh[k], v) for k, v in state.items() if v.is_floating_point() and v.numel() > 1)
    written = load_file(str(_write_artifact(tmp_path / "a", _legacy(state)) / "model.safetensors"))
    assert torch.equal(written["human_head.weight"], state["_heads.human.weight"])


class TestReviewRegressions:
    """Edge cases from the #635 review: global defaults, a file replaced during loading, empty heads."""

    def test_global_default_dtype_and_device_do_not_reach_verification(self, tmp_path, targets):
        path, state = _human_only(tmp_path)
        dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            with torch.device("meta"):  # a non-CPU default device, as MPS or CUDA would be
                wrapper = _load(path, targets)
        finally:
            torch.set_default_dtype(dtype)
        assert torch.get_default_dtype() == dtype
        live = wrapper.model.state_dict()
        assert all(live[k].device.type == "cpu" for k in live)
        assert torch.equal(live["_heads.human.weight"], state["_heads.human.weight"])
        assert live["_heads.human.weight"].dtype == torch.float32

    def test_a_weights_file_replaced_during_loading_is_rejected(self, tmp_path, targets):
        path, _ = _human_only(tmp_path)
        other = _tiny_state({"human": HEADS["human"]}, seed=5)
        from safetensors.torch import load_file as real_load_file

        def load_then_replace(filename, device="cpu"):
            tensors = real_load_file(filename, device=device)
            save_file({k: v.contiguous() for k, v in _legacy(other).items()}, filename)  # replaced after the read
            return tensors

        with patch("safetensors.torch.load_file", side_effect=load_then_replace):
            with pytest.raises(ValueError, match="changed while it was loaded"):
                _load(path, targets)

    def test_zero_track_head_is_rejected(self, tmp_path, targets):
        path, state = _human_only(tmp_path)
        saved = _legacy(state)
        saved["human_head.weight"] = torch.zeros(0, 1920, 1)
        saved["human_head.bias"] = torch.zeros(0)
        _write_artifact(path, saved, enable_mouse_head=False)
        with pytest.raises(ValueError, match="tracks >= 1"):
            _load(path, targets)

    def test_a_config_replaced_after_hashing_is_rejected(self, tmp_path, targets):
        """The architecture is built from the hashed config bytes, or the load fails."""
        from regrex.models import _borzoi_loading

        path, _ = _human_only(tmp_path)
        real_resolve = _borzoi_loading.resolve_artifact

        def resolve_then_replace(*args, **kwargs):
            artifact = real_resolve(*args, **kwargs)  # hashes config.json
            config = json.loads((path / "config.json").read_text())
            (path / "config.json").write_text(json.dumps({**config, "bins_to_return": 5}))
            return artifact

        with patch.object(_borzoi_loading, "resolve_artifact", side_effect=resolve_then_replace):
            with pytest.raises(ValueError, match="config.json changed while it was loaded"):
                _load(path, targets)

    def test_a_replacement_head_keeping_the_saved_tensors_is_not_as_loaded(self, tmp_path, targets):
        """A head_factory head that copies the saved weight and bias but adds a parameter changes
        predictions, so it must not be reported as the artifact's head."""

        class ScaledConv(torch.nn.Conv1d):
            def __init__(self, source: torch.nn.Conv1d) -> None:
                super().__init__(source.in_channels, source.out_channels, 1)
                self.load_state_dict(source.state_dict())
                self.scale = torch.nn.Parameter(torch.tensor(2.0))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return super().forward(x) * self.scale

        class SameTensorsOtherForward(torch.nn.Conv1d):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return -super().forward(x)

        for replacement in (ScaledConv, SameTensorsOtherForward):
            path, _ = _human_only(tmp_path / replacement.__name__)
            wrapper = _load(path, targets).eval()
            original = wrapper.model._heads["human"]
            with torch.no_grad():
                before = wrapper(_onehot())["human"]
            if replacement is ScaledConv:
                head = ScaledConv(original)
            else:
                head = SameTensorsOtherForward(original.in_channels, original.out_channels, 1)
                head.load_state_dict(original.state_dict())
            wrapper.model._heads["human"] = head
            with torch.no_grad():
                assert not torch.equal(wrapper(_onehot())["human"], before)  # predictions changed
            [start] = pretrained_starts(wrapper)
            assert start["heads"]["human"]["as_loaded"] is False, replacement.__name__
            assert start["trunk"]["as_loaded"] is True
            assert start["heads"]["human"]["class"] == "torch.nn.modules.conv.Conv1d"
