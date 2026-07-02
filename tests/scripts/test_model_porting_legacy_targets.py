"""Tests for the legacy-checkpoint target porting script.

Covers the string-rewrite core (``port_value``), the file-level driver
(``port_checkpoint``), output-path derivation, and the ``main`` CLI. Uses small
synthetic checkpoints (plain dicts + OmegaConf configs) rather than real model
weights.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import DictConfig, ListConfig, OmegaConf

_SCRIPT = Path(__file__).parents[2] / "scripts" / "model_porting" / "port_legacy_targets.py"
_spec = importlib.util.spec_from_file_location("port_legacy_targets", _SCRIPT)
porting = importlib.util.module_from_spec(_spec)
sys.modules["port_legacy_targets"] = porting
_spec.loader.exec_module(porting)


def _make_checkpoint():
    """A synthetic checkpoint mixing plain and OmegaConf structures."""
    return {
        "state_dict": {"layer.weight": torch.zeros(2, 3)},
        "hyper_parameters": {
            "model_config": OmegaConf.create(
                {"_target_": "enhancerdesigner.models.dilated_cnn.create_dilated_cnn", "num_filters": 128}
            ),
            "metrics": [{"_target_": "enhancerdesigner.training.metrics.Foo"}],
            "plain_target": "enhancerdesigner.a.b.C",
            "already_regrex": "regrex.models.enformer.create_enformer",
            "unrelated": "some.other.package",
        },
    }


class TestPortValue:
    def test_rewrites_legacy_string(self):
        counter = [0]
        out = porting.port_value("enhancerdesigner.models.foo.Bar", counter)
        assert out == "regrex.models.foo.Bar"
        assert counter[0] == 1

    def test_leaves_non_legacy_string_untouched(self):
        counter = [0]
        assert porting.port_value("regrex.already.here", counter) == "regrex.already.here"
        assert porting.port_value("torch.nn.Linear", counter) == "torch.nn.Linear"
        assert counter[0] == 0

    def test_only_rewrites_prefix_not_substring(self):
        counter = [0]
        # A legacy token that is not at the start must not be rewritten.
        out = porting.port_value("x.enhancerdesigner.models.foo", counter)
        assert out == "x.enhancerdesigner.models.foo"
        assert counter[0] == 0

    def test_recurses_dict_list_tuple(self):
        counter = [0]
        obj = {
            "a": "enhancerdesigner.a",
            "b": ["enhancerdesigner.b", "keep"],
            "c": ("enhancerdesigner.c", 1),
        }
        out = porting.port_value(obj, counter)
        assert out["a"] == "regrex.a"
        assert out["b"] == ["regrex.b", "keep"]
        assert out["c"] == ("regrex.c", 1)
        assert isinstance(out["c"], tuple)
        assert counter[0] == 3

    def test_leaves_non_string_scalars_untouched(self):
        counter = [0]
        assert porting.port_value(42, counter) == 42
        assert porting.port_value(None, counter) is None
        assert counter[0] == 0

    def test_omegaconf_dictconfig_rewritten_and_type_preserved(self):
        counter = [0]
        cfg = OmegaConf.create({"_target_": "enhancerdesigner.models.x.Y", "n": 3})
        out = porting.port_value(cfg, counter)
        assert isinstance(out, DictConfig)
        assert out["_target_"] == "regrex.models.x.Y"
        assert out["n"] == 3
        assert counter[0] == 1

    def test_omegaconf_listconfig_rewritten_and_type_preserved(self):
        counter = [0]
        cfg = OmegaConf.create(["enhancerdesigner.a", "keep", "enhancerdesigner.b"])
        out = porting.port_value(cfg, counter)
        assert isinstance(out, ListConfig)
        assert list(out) == ["regrex.a", "keep", "regrex.b"]
        assert counter[0] == 2

    def test_omegaconf_struct_and_readonly_flags_restored(self):
        counter = [0]
        cfg = OmegaConf.create({"_target_": "enhancerdesigner.models.x.Y"})
        OmegaConf.set_struct(cfg, True)
        OmegaConf.set_readonly(cfg, True)

        out = porting.port_value(cfg, counter)

        assert out["_target_"] == "regrex.models.x.Y"
        assert OmegaConf.is_struct(out) is True
        assert OmegaConf.is_readonly(out) is True

    def test_omegaconf_nested_struct_flag_preserved_as_none(self):
        counter = [0]
        cfg = OmegaConf.create({"outer": {"_target_": "enhancerdesigner.a"}})
        # Nested node inherits struct from the parent (its own flag is None).
        assert OmegaConf.is_struct(cfg.outer) is None

        out = porting.port_value(cfg, counter)

        assert out["outer"]["_target_"] == "regrex.a"
        assert OmegaConf.is_struct(out.outer) is None


class TestPortCheckpoint:
    def test_writes_ported_copy_and_preserves_weights(self, tmp_path):
        src = tmp_path / "model.ckpt"
        dst = tmp_path / "model.regrex.ckpt"
        torch.save(_make_checkpoint(), src)

        n = porting.port_checkpoint(src, dst, in_place=False, dry_run=False)

        assert n == 3  # model_config, metrics list entry, plain_target
        assert dst.is_file()
        ported = torch.load(dst, map_location="cpu", weights_only=False)
        hp = ported["hyper_parameters"]
        assert hp["model_config"]["_target_"] == "regrex.models.dilated_cnn.create_dilated_cnn"
        assert hp["metrics"][0]["_target_"] == "regrex.training.metrics.Foo"
        assert hp["plain_target"] == "regrex.a.b.C"
        assert hp["already_regrex"] == "regrex.models.enformer.create_enformer"
        assert hp["unrelated"] == "some.other.package"
        # Weights are untouched.
        assert torch.equal(ported["state_dict"]["layer.weight"], torch.zeros(2, 3))
        # OmegaConf container type is preserved.
        assert isinstance(hp["model_config"], DictConfig)

    def test_no_op_when_already_regrex_native(self, tmp_path):
        src = tmp_path / "clean.ckpt"
        dst = tmp_path / "clean.regrex.ckpt"
        torch.save(
            {"state_dict": {}, "hyper_parameters": {"model_config": {"_target_": "regrex.models.x.Y"}}},
            src,
        )

        n = porting.port_checkpoint(src, dst, in_place=False, dry_run=False)

        assert n == 0
        assert not dst.exists()  # nothing written on a no-op

    def test_dry_run_reports_without_writing(self, tmp_path):
        src = tmp_path / "model.ckpt"
        dst = tmp_path / "model.regrex.ckpt"
        torch.save(_make_checkpoint(), src)

        n = porting.port_checkpoint(src, dst, in_place=False, dry_run=True)

        assert n == 3
        assert not dst.exists()

    def test_in_place_overwrites_and_keeps_backup(self, tmp_path):
        src = tmp_path / "model.ckpt"
        torch.save(_make_checkpoint(), src)

        n = porting.port_checkpoint(src, src, in_place=True, dry_run=False)

        assert n == 3
        backup = src.with_suffix(".ckpt.bak")
        assert backup.is_file()
        # Original (via backup) still has the legacy target.
        original = torch.load(backup, map_location="cpu", weights_only=False)
        assert original["hyper_parameters"]["model_config"]["_target_"].startswith("enhancerdesigner.")
        # In-place file is now ported.
        ported = torch.load(src, map_location="cpu", weights_only=False)
        assert ported["hyper_parameters"]["model_config"]["_target_"].startswith("regrex.")

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            porting.port_checkpoint(tmp_path / "nope.ckpt", tmp_path / "out.ckpt", in_place=False, dry_run=False)


class TestDefaultOutput:
    def test_default_output_naming(self):
        assert porting._default_output(Path("model.ckpt")).name == "model.regrex.ckpt"
        assert porting._default_output(Path("/a/b/best.ckpt")) == Path("/a/b/best.regrex.ckpt")


class TestMainCLI:
    def test_default_output_path(self, tmp_path):
        src = tmp_path / "model.ckpt"
        torch.save(_make_checkpoint(), src)

        rc = porting.main([str(src)])

        assert rc == 0
        assert (tmp_path / "model.regrex.ckpt").is_file()

    def test_explicit_output_flag(self, tmp_path):
        src = tmp_path / "model.ckpt"
        out = tmp_path / "custom" / "ported.ckpt"
        torch.save(_make_checkpoint(), src)

        rc = porting.main([str(src), "-o", str(out)])

        assert rc == 0
        assert out.is_file()

    def test_dry_run_flag_writes_nothing(self, tmp_path):
        src = tmp_path / "model.ckpt"
        torch.save(_make_checkpoint(), src)

        rc = porting.main([str(src), "--dry-run"])

        assert rc == 0
        assert not (tmp_path / "model.regrex.ckpt").exists()

    def test_output_matching_input_errors_without_in_place(self, tmp_path, capsys):
        src = tmp_path / "model.ckpt"
        torch.save(_make_checkpoint(), src)

        rc = porting.main([str(src), "-o", str(src)])

        assert rc == 1
        assert "Error" in capsys.readouterr().err
        # Original checkpoint is left untouched (still legacy, no backup written).
        original = torch.load(src, map_location="cpu", weights_only=False)
        assert original["hyper_parameters"]["model_config"]["_target_"].startswith("enhancerdesigner.")
        assert not src.with_suffix(".ckpt.bak").exists()

    def test_missing_file_returns_error_code(self, tmp_path, capsys):
        rc = porting.main([str(tmp_path / "nope.ckpt")])

        assert rc == 1
        assert "Error" in capsys.readouterr().err
