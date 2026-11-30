"""Tests for regrex.hub.model_card module."""

import pytest
import torch

from regrex.hub.model_card import (
    _extract_hyperparameters,
    _format_metric_value,
    _get_architecture,
    generate_model_card,
)


@pytest.fixture()
def checkpoint_path(tmp_path):
    """Create a minimal checkpoint with hyperparameters."""
    ckpt = tmp_path / "model.ckpt"
    torch.save(
        {
            "hyper_parameters": {
                "model_config": {"_target_": "regrex.models.enformer.create_enformer"},
                "target_names": ["DNASE:K562", "H3K27ac:HepG2"],
                "species": "Homo_sapiens",
            }
        },
        ckpt,
    )
    return ckpt


@pytest.fixture()
def checkpoint_no_hparams(tmp_path):
    """Create a checkpoint with no hyper_parameters key."""
    ckpt = tmp_path / "empty.ckpt"
    torch.save({"state_dict": {}}, ckpt)
    return ckpt


class TestExtractHyperparameters:
    """Tests for _extract_hyperparameters()."""

    def test_returns_hparams_dict(self, checkpoint_path):
        hparams = _extract_hyperparameters(checkpoint_path)
        assert hparams["species"] == "Homo_sapiens"
        assert len(hparams["target_names"]) == 2

    def test_returns_empty_dict_when_missing(self, checkpoint_no_hparams):
        hparams = _extract_hyperparameters(checkpoint_no_hparams)
        assert hparams == {}


class TestGetArchitecture:
    """Tests for _get_architecture()."""

    def test_extracts_enformer(self):
        hparams = {"model_config": {"_target_": "regrex.models.enformer.create_enformer"}}
        assert _get_architecture(hparams) == "enformer"

    def test_extracts_borzoi(self):
        hparams = {"model_config": {"_target_": "regrex.models.borzoi.create_borzoi"}}
        assert _get_architecture(hparams) == "borzoi"

    def test_extracts_dilated_cnn(self):
        hparams = {"model_config": {"_target_": "regrex.models.dilated_cnn.create_dilated_cnn"}}
        assert _get_architecture(hparams) == "dilated_cnn"

    def test_returns_none_when_no_model_config(self):
        assert _get_architecture({}) is None

    def test_returns_none_when_no_target(self):
        hparams = {"model_config": {"_target_": ""}}
        assert _get_architecture(hparams) is None

    def test_handles_non_dict_model_config(self):
        """DictConfig-like objects with attribute access."""

        class FakeConfig:
            _target_ = "regrex.models.enformer.create_enformer"

        hparams = {"model_config": FakeConfig()}
        assert _get_architecture(hparams) == "enformer"


class TestGenerateModelCard:
    """Tests for generate_model_card()."""

    def test_contains_yaml_frontmatter(self, checkpoint_path):
        card = generate_model_card(checkpoint_path, "org/my-model")
        assert card.startswith("---\n")
        assert "library_name: regrex" in card
        assert "---" in card.split("\n", 1)[1]

    def test_contains_repo_id_header(self, checkpoint_path):
        card = generate_model_card(checkpoint_path, "org/my-model")
        assert "# org/my-model" in card

    def test_contains_architecture(self, checkpoint_path):
        card = generate_model_card(checkpoint_path, "org/my-model")
        assert "**Architecture:** enformer" in card

    def test_contains_species(self, checkpoint_path):
        card = generate_model_card(checkpoint_path, "org/my-model")
        assert "**Species:** Homo_sapiens" in card

    def test_contains_track_count(self, checkpoint_path):
        card = generate_model_card(checkpoint_path, "org/my-model")
        assert "**Number of tracks:** 2" in card

    def test_lists_target_tracks(self, checkpoint_path):
        card = generate_model_card(checkpoint_path, "org/my-model")
        assert "- DNASE:K562" in card
        assert "- H3K27ac:HepG2" in card

    def test_truncates_many_tracks(self, tmp_path):
        ckpt = tmp_path / "many.ckpt"
        torch.save(
            {
                "hyper_parameters": {
                    "target_names": [f"track_{i}" for i in range(50)],
                    "species": "Mus_musculus",
                }
            },
            ckpt,
        )
        card = generate_model_card(ckpt, "org/big-model")
        assert "... (40 more)" in card
        assert "track_0" in card
        assert "track_49" not in card

    def test_includes_description(self, checkpoint_path):
        card = generate_model_card(checkpoint_path, "org/my-model", description="Test model.")
        assert "Test model." in card

    def test_includes_custom_tags(self, checkpoint_path):
        card = generate_model_card(checkpoint_path, "org/my-model", tags=["custom-tag"])
        assert "custom-tag" in card

    def test_contains_usage_snippet(self, checkpoint_path):
        card = generate_model_card(checkpoint_path, "org/my-model")
        assert 'load_model("org/my-model")' in card

    def test_handles_missing_hparams(self, checkpoint_no_hparams):
        card = generate_model_card(checkpoint_no_hparams, "org/empty")
        assert "# org/empty" in card
        assert "**Species:** unknown" in card
        assert "**Number of tracks:** 0" in card

    def test_includes_metrics_table(self, checkpoint_path):
        metrics = {"train/loss_epoch": 0.12345678, "val/loss": 0.2345, "epoch": 67}
        card = generate_model_card(checkpoint_path, "org/my-model", metrics=metrics)
        assert "## Metrics" in card
        assert "| Metric | Value |" in card
        assert "| train/loss_epoch | 0.1235 |" in card
        assert "| val/loss | 0.2345 |" in card

    def test_per_track_metrics_in_details_block(self, checkpoint_path):
        metrics = {
            "train/loss_epoch": 0.18,
            "train/corr/Astrocyte": 0.80,
            "val/corr/Astrocyte": 0.67,
        }
        card = generate_model_card(checkpoint_path, "org/my-model", metrics=metrics)
        assert "## Metrics" in card
        assert "<details>" in card
        assert "<summary>Per-track metrics</summary>" in card
        assert "| train/corr/Astrocyte | 0.8000 |" in card
        assert "| val/corr/Astrocyte | 0.6700 |" in card
        assert "</details>" in card
        # Aggregate should NOT be in details block
        assert "| train/loss_epoch | 0.1800 |" in card

    def test_no_metrics_section_when_none(self, checkpoint_path):
        card = generate_model_card(checkpoint_path, "org/my-model", metrics=None)
        assert "## Metrics" not in card

    def test_metrics_with_integer_values(self, checkpoint_path):
        metrics = {"epoch": 10, "step": 5000}
        card = generate_model_card(checkpoint_path, "org/my-model", metrics=metrics)
        assert "| epoch | 10 |" in card
        assert "| step | 5000 |" in card

    def test_only_per_track_metrics_no_aggregate_header(self, checkpoint_path):
        metrics = {
            "train/corr/track_a": 0.9,
            "val/corr/track_a": 0.7,
        }
        card = generate_model_card(checkpoint_path, "org/my-model", metrics=metrics)
        assert "## Metrics" not in card
        assert "<details>" in card

    def test_tags_rendered_as_yaml_list_items(self, checkpoint_path):
        # Template renders tags as a YAML list (one item per line with leading dash),
        # not as an inline Python list like ["pytorch", "lightning"].
        card = generate_model_card(checkpoint_path, "org/my-model")
        assert "- pytorch" in card
        assert "- lightning" in card
        assert "- regrex" in card
        # Tags render as a YAML block list, not an inline list
        assert "tags: [" not in card

    def test_metrics_are_sorted_alphabetically(self, checkpoint_path):
        # Template uses dictsort, so aggregate metrics appear in key-sorted order.
        metrics = {"val/loss": 0.2, "train/loss_epoch": 0.1, "epoch": 5}
        card = generate_model_card(checkpoint_path, "org/my-model", metrics=metrics)
        epoch_pos = card.index("| epoch |")
        train_pos = card.index("| train/loss_epoch |")
        val_pos = card.index("| val/loss |")
        assert epoch_pos < train_pos < val_pos

    def test_no_description_omits_description_block(self, checkpoint_path):
        card = generate_model_card(checkpoint_path, "org/my-model", description=None)
        # Only the header line should follow the frontmatter; no extra paragraph.
        assert "None" not in card

    def test_species_list_rendered_as_joined_string(self, tmp_path):
        # DilatedCNN checkpoints store species as a list; render it readably,
        # not as a Python list repr like ['macaque'].
        ckpt = tmp_path / "list_species.ckpt"
        torch.save({"hyper_parameters": {"target_names": ["t"], "species": ["macaque"]}}, ckpt)
        card = generate_model_card(ckpt, "org/m")
        assert "**Species:** macaque" in card
        assert "['macaque']" not in card

    def test_no_license_by_default(self, checkpoint_path):
        card = generate_model_card(checkpoint_path, "org/my-model")
        assert "license:" not in card

    def test_includes_spdx_license(self, checkpoint_path):
        card = generate_model_card(checkpoint_path, "org/my-model", license="mit")
        assert "license: mit" in card
        assert "license_name:" not in card
        assert "license_link:" not in card

    def test_includes_custom_license_with_name_and_link(self, checkpoint_path):
        card = generate_model_card(
            checkpoint_path,
            "org/my-model",
            license="other",
            license_name="allen-institute-software-license",
            license_link="LICENSE",
        )
        # License metadata must sit inside the YAML front-matter, before the H1.
        frontmatter = card.split("---", 2)[1]
        assert "license: other" in frontmatter
        assert "license_name: allen-institute-software-license" in frontmatter
        assert "license_link: LICENSE" in frontmatter


class TestFormatMetricValue:
    """Tests for _format_metric_value()."""

    def test_float_formatted_to_four_decimal_places(self):
        assert _format_metric_value(0.123456789) == "0.1235"

    def test_float_zero(self):
        assert _format_metric_value(0.0) == "0.0000"

    def test_float_negative(self):
        assert _format_metric_value(-0.5) == "-0.5000"

    def test_integer_returned_as_string(self):
        assert _format_metric_value(42) == "42"

    def test_integer_zero(self):
        assert _format_metric_value(0) == "0"

    def test_integer_large(self):
        assert _format_metric_value(100000) == "100000"
