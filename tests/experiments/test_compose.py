"""Tests for the Hydra Compose API helper pinned to conf/."""

import pytest
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from regrex.experiments.compose import compose_experiment_config


class TestComposeExperimentConfig:
    @pytest.mark.parametrize("value", [None, [None, "None"], {"nested": None}])
    def test_nested_none_is_hydra_null(self, value) -> None:
        cfg = compose_experiment_config("config_evaluate", {"++custom": {"value": value}})

        assert OmegaConf.to_container(cfg.custom) == {"value": value}

    @pytest.mark.parametrize("override_source", ["config", "mapping", "extra"])
    def test_custom_searchpath_is_preserved(self, tmp_path, override_source) -> None:
        additional = tmp_path / "additional"
        additional.mkdir()
        (additional / "external.yaml").write_text("seed: 17\n", encoding="utf-8")
        config = {"defaults": ["external", "_self_"]}
        searchpath = [f"file://{additional}"]
        if override_source == "config":
            config["hydra"] = {"searchpath": searchpath}
        OmegaConf.save(OmegaConf.create(config), tmp_path / "custom.yaml")

        cfg = compose_experiment_config(
            "custom",
            config_dir=tmp_path,
            overrides={"hydra.searchpath": searchpath} if override_source == "mapping" else None,
            extra_overrides=[f'hydra.searchpath=["file://{additional}"]'] if override_source == "extra" else (),
        )

        assert cfg.seed == 17
        assert cfg.hydra.searchpath[0] == searchpath[0]

    def test_custom_config_directory(self, tmp_path, monkeypatch) -> None:
        config_dir = tmp_path / "custom configs"
        config_dir.mkdir()
        (config_dir / "standalone.yaml").write_text("seed: 7\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)

        cfg = compose_experiment_config(
            "standalone", config_dir="custom configs", overrides={"seed": 42}, extra_overrides=["seed=99"]
        )

        assert cfg.seed == 99

    def test_custom_config_inherits_bundled_preset(self, tmp_path) -> None:
        (tmp_path / "custom.yaml").write_text(
            "defaults:\n  - config_evaluate\n  - _self_\nseed: 42\n", encoding="utf-8"
        )

        cfg = compose_experiment_config("custom", config_dir=tmp_path)

        assert cfg.seed == 42
        assert cfg.hydra.run.dir == "hydraruns/eval"

    def test_custom_preset_wins_over_bundled_preset(self, tmp_path) -> None:
        (tmp_path / "custom.yaml").write_text("defaults:\n  - config_evaluate\n", encoding="utf-8")
        (tmp_path / "config_evaluate.yaml").write_text("seed: 17\n", encoding="utf-8")

        cfg = compose_experiment_config("custom", config_dir=tmp_path)

        assert cfg.seed == 17

    def test_runtime_metadata_remains_unresolved(self, monkeypatch) -> None:
        monkeypatch.setattr(HydraConfig.instance(), "cfg", None)
        cfg = compose_experiment_config("config_evaluate")

        assert OmegaConf.is_missing(cfg.hydra.runtime, "output_dir")
        assert not HydraConfig.initialized()

    def test_composes_pinned_conf_tree(self) -> None:
        cfg = compose_experiment_config("config_evaluate")
        assert cfg is not None

    def test_none_override_is_omitted(self) -> None:
        default_cfg = compose_experiment_config("config_evaluate")
        cfg = compose_experiment_config("config_evaluate", overrides={"seed": None})
        assert cfg.seed == default_cfg.seed

    def test_keyword_override_applies(self) -> None:
        cfg = compose_experiment_config("config_evaluate", overrides={"seed": 123})
        assert cfg.seed == 123

    def test_extra_overrides_win_over_keyword_overrides(self) -> None:
        cfg = compose_experiment_config(
            "config_evaluate",
            overrides={"seed": 123},
            extra_overrides=["seed=456"],
        )
        assert cfg.seed == 456

    def test_string_override_escapes_hydra_metacharacters(self) -> None:
        output_dir = "runs/name=trial, one"

        cfg = compose_experiment_config("config_evaluate", overrides={"output_dir": output_dir})

        assert cfg.output_dir == output_dir
