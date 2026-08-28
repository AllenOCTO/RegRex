"""Tests for deterministic scientific experiment identity."""

from regrex.experiments.identity import (
    compute_experiment_id,
    resolve_config_for_identity,
    scientific_config_view,
)


class TestComputeExperimentId:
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
            "trainer": {"devices": 8, "num_workers": 16},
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


class TestScientificConfigView:
    def test_drops_excluded_subtree_and_key_names(self):
        view = scientific_config_view(
            {
                "model": {"name": "dilated_cnn"},
                "hydra": {"run": {"dir": "a"}},
                "trainer": {"num_workers": 4},
            }
        )
        assert view == {"model": {"name": "dilated_cnn"}, "trainer": {}}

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
