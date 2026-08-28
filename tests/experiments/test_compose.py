"""Tests for the Hydra Compose API helper pinned to conf/."""

from regrex.experiments.compose import compose_experiment_config


class TestComposeExperimentConfig:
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
