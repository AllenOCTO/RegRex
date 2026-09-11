"""Tests for deterministic scientific experiment identity."""

import pytest
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from regrex.experiments.compose import compose_experiment_config
from regrex.experiments.identity import (
    EXPERIMENT_ID_SCHEMA_VERSION,
    compute_experiment_id,
    resolve_config_for_identity,
    scientific_config_view,
)


class TestComputeExperimentId:
    @pytest.mark.parametrize("as_omegaconf", [False, True])
    @pytest.mark.parametrize(
        "operational",
        [
            {"trainer": {"default_root_dir": "/tmp/run"}},
            {"callbacks": {"model_checkpoint": {"dirpath": "${hydra:run.dir}"}}},
        ],
    )
    def test_adding_operational_only_branch_preserves_identity(self, operational, as_omegaconf):
        config = {"seed": 7, **operational}
        if as_omegaconf:
            config = OmegaConf.create(config)

        assert compute_experiment_id(config) == compute_experiment_id({"seed": 7})

    def test_composed_training_identity_ignores_output_destinations(self, monkeypatch):
        monkeypatch.setattr(HydraConfig.instance(), "cfg", None)
        config = compose_experiment_config("config_train", {"name": "example"})
        original_id = compute_experiment_id(config)

        config.hydra.run.dir = "/tmp/another-run"
        config.trainer.default_root_dir = "/tmp/another-root"
        config.callbacks.model_checkpoint.dirpath = "/tmp/another-checkpoint"

        assert compute_experiment_id(config) == original_id
        config.learning_rate *= 2
        assert compute_experiment_id(config) != original_id
        assert not HydraConfig.initialized()

    def test_stable_across_key_ordering(self):
        a = {"model": {"name": "dilated_cnn", "depth": 4}, "seed": 1}
        b = {"seed": 1, "model": {"depth": 4, "name": "dilated_cnn"}}
        assert compute_experiment_id(a) == compute_experiment_id(b)

    def test_stable_across_dict_and_dictconfig(self):
        from omegaconf import OmegaConf

        raw = {"model": {"name": "dilated_cnn"}, "seed": 1}
        assert compute_experiment_id(raw) == compute_experiment_id(OmegaConf.create(raw))

    def test_changes_with_scientific_key(self):
        base = {"model": {"name": "dilated_cnn"}, "seed": 1}
        changed = {"model": {"name": "enformer"}, "seed": 1}
        assert compute_experiment_id(base) != compute_experiment_id(changed)

    @pytest.mark.parametrize("as_omegaconf", [False, True])
    @pytest.mark.parametrize("key", ["devices", "num_nodes"])
    def test_training_topology_changes_identity(self, key, as_omegaconf):
        base = {"trainer": {key: 1}, "seed": 7}
        changed = {"trainer": {key: 4}, "seed": 7}
        if as_omegaconf:
            base = OmegaConf.create(base)
            changed = OmegaConf.create(changed)

        assert compute_experiment_id(base) != compute_experiment_id(changed)
        assert compute_experiment_id(base) != compute_experiment_id({"seed": 7})

    def test_unchanged_by_default_excluded_keys(self):
        base = {
            "model": {"name": "dilated_cnn"},
            "hydra": {"run": {"dir": "a"}},
            "trainer": {"devices": 1, "num_workers": 4},
            "output_dir": "/tmp/a",
            "logger": {"project": "x"},
            "plot": {"dpi": 300},
        }
        changed = {
            "model": {"name": "dilated_cnn"},
            "hydra": {"run": {"dir": "b"}},
            "trainer": {"devices": 1, "num_workers": 16},
            "output_dir": "/tmp/b",
            "logger": {"project": "y"},
            "plot": {"dpi": 72},
        }
        assert compute_experiment_id(base) == compute_experiment_id(changed)

    def test_excludes_hydra_output_interpolation_before_resolution(self):
        from omegaconf import OmegaConf

        config = OmegaConf.create(
            {
                "model": {"name": "dilated_cnn"},
                "output_path": "${hydra:run.dir}/artifacts",
            }
        )

        assert compute_experiment_id(config) == compute_experiment_id({"model": {"name": "dilated_cnn"}})

    def test_length_is_configurable(self):
        assert len(compute_experiment_id({"a": 1}, length=8)) == 8

    def test_schema_version_changes_id(self):
        config = {"a": 1}
        assert compute_experiment_id(config, schema_version=1) != compute_experiment_id(config, schema_version=2)

    def test_default_schema_versions_topology_policy(self):
        assert EXPERIMENT_ID_SCHEMA_VERSION == 2
        assert compute_experiment_id({"seed": 7}) == compute_experiment_id({"seed": 7}, schema_version=2)


class TestScientificConfigView:
    def test_drops_excluded_subtree_and_key_names(self):
        view = scientific_config_view(
            {
                "model": {"name": "dilated_cnn"},
                "hydra": {"run": {"dir": "a"}},
                "trainer": {"num_workers": 4},
            }
        )
        assert view == {"model": {"name": "dilated_cnn"}}

    def test_preserves_explicit_empty_containers_and_sequence_positions(self):
        config = {"empty": {}, "steps": [{"num_workers": 4}, {"depth": 2}], "empty_list": []}

        assert scientific_config_view(config) == {"empty": {}, "steps": [{}, {"depth": 2}], "empty_list": []}

    def test_preserves_scientific_siblings(self):
        config = {"trainer": {"devices": 1, "num_nodes": 2, "max_epochs": 5, "num_workers": 4}}

        assert scientific_config_view(config) == {"trainer": {"devices": 1, "num_nodes": 2, "max_epochs": 5}}

    def test_keeps_scientific_keys_untouched(self):
        view = scientific_config_view({"loss": {"name": "poisson"}, "seed": 7})
        assert view == {"loss": {"name": "poisson"}, "seed": 7}


class TestResolveConfigForIdentity:
    def test_resolves_scientific_interpolations_after_filtering(self):
        from omegaconf import OmegaConf

        config = OmegaConf.create(
            {
                "seed": 7,
                "derived_seed": "${seed}",
                "output_path": "${hydra:run.dir}/artifacts",
            }
        )

        assert resolve_config_for_identity(config) == {"seed": 7, "derived_seed": 7}
