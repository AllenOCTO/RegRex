"""Tests for enhancerdesigner.hub.metrics module."""

import json

from enhancerdesigner.hub.metrics import (
    _find_wandb_summary,
    _split_metric_key,
    classify_metrics,
    load_metrics_from_wandb,
)


class TestClassifyMetrics:
    """Tests for classify_metrics()."""

    def test_separates_aggregate_from_per_track_slash(self):
        metrics = {
            "train/loss_epoch": 0.18,
            "val/loss": 0.22,
            "val/corr": 0.58,
            "epoch": 67,
            "train/corr/Astrocyte": 0.80,
            "val/corr/Astrocyte": 0.67,
            "train/corr/OPC": 0.85,
        }
        aggregate, per_track = classify_metrics(metrics)
        assert "train/loss_epoch" in aggregate
        assert "val/loss" in aggregate
        assert "val/corr" in aggregate
        assert "epoch" in aggregate
        assert "train/corr/Astrocyte" in per_track
        assert "val/corr/Astrocyte" in per_track
        assert "train/corr/OPC" in per_track

    def test_separates_aggregate_from_per_track_double_underscore(self):
        metrics = {
            "train__loss": 0.18,
            "eval__corr__mean": 0.58,
            "eval__corr__track_a": 0.80,
            "eval__corr__track_b": 0.67,
        }
        aggregate, per_track = classify_metrics(metrics)
        assert "train__loss" in aggregate
        assert "eval__corr__mean" in per_track  # 3 segments
        assert "eval__corr__track_a" in per_track
        assert "eval__corr__track_b" in per_track

    def test_all_aggregate_when_no_per_track(self):
        metrics = {"loss": 0.1, "epoch": 10, "lr": 0.001}
        aggregate, per_track = classify_metrics(metrics)
        assert aggregate == metrics
        assert per_track == {}

    def test_empty_metrics(self):
        aggregate, per_track = classify_metrics({})
        assert aggregate == {}
        assert per_track == {}


class TestSplitMetricKey:
    """Tests for _split_metric_key()."""

    def test_slash_separator(self):
        assert _split_metric_key("train/corr/Astrocyte") == ["train", "corr", "Astrocyte"]

    def test_double_underscore_separator(self):
        assert _split_metric_key("eval__corr__mean") == ["eval", "corr", "mean"]

    def test_no_separator(self):
        assert _split_metric_key("epoch") == ["epoch"]

    def test_prefers_double_underscore(self):
        # If key has __, split by that (even if / also present)
        assert _split_metric_key("train__corr/weird") == ["train", "corr/weird"]


class TestFindWandbSummary:
    """Tests for _find_wandb_summary()."""

    def test_explicit_run_dir(self, tmp_path):
        run_dir = tmp_path / "run-123"
        files_dir = run_dir / "files"
        files_dir.mkdir(parents=True)
        summary = files_dir / "wandb-summary.json"
        summary.write_text("{}")

        assert _find_wandb_summary(tmp_path / "model.ckpt", run_dir) == summary

    def test_explicit_run_dir_missing(self, tmp_path):
        run_dir = tmp_path / "nonexistent"
        assert _find_wandb_summary(tmp_path / "model.ckpt", run_dir) is None

    def test_auto_discover_via_latest_run(self, tmp_path):
        # Simulate: experiment_dir/checkpoints/last.ckpt
        #           experiment_dir/wandb/latest-run/files/wandb-summary.json
        checkpoints_dir = tmp_path / "checkpoints"
        checkpoints_dir.mkdir()
        ckpt = checkpoints_dir / "last.ckpt"
        ckpt.touch()

        wandb_dir = tmp_path / "wandb"
        latest_run = wandb_dir / "latest-run" / "files"
        latest_run.mkdir(parents=True)
        summary = latest_run / "wandb-summary.json"
        summary.write_text("{}")

        assert _find_wandb_summary(ckpt) == summary

    def test_auto_discover_via_run_glob(self, tmp_path):
        checkpoints_dir = tmp_path / "checkpoints"
        checkpoints_dir.mkdir()
        ckpt = checkpoints_dir / "last.ckpt"
        ckpt.touch()

        wandb_dir = tmp_path / "wandb"
        run_dir = wandb_dir / "run-20260202_215354-abc123" / "files"
        run_dir.mkdir(parents=True)
        summary = run_dir / "wandb-summary.json"
        summary.write_text("{}")

        assert _find_wandb_summary(ckpt) == summary

    def test_returns_none_when_no_wandb_dir(self, tmp_path):
        checkpoints_dir = tmp_path / "checkpoints"
        checkpoints_dir.mkdir()
        ckpt = checkpoints_dir / "last.ckpt"
        ckpt.touch()

        assert _find_wandb_summary(ckpt) is None


class TestLoadMetricsFromWandb:
    """Tests for load_metrics_from_wandb()."""

    def test_loads_numeric_metrics(self, tmp_path):
        checkpoints_dir = tmp_path / "checkpoints"
        checkpoints_dir.mkdir()
        ckpt = checkpoints_dir / "last.ckpt"
        ckpt.touch()

        wandb_dir = tmp_path / "wandb" / "latest-run" / "files"
        wandb_dir.mkdir(parents=True)
        summary_data = {
            "train/loss_epoch": 0.18,
            "val/corr": 0.58,
            "epoch": 67,
            "_step": 34295,
            "_runtime": 137061,
            "val/correlation_heatmap": {"_type": "image-file", "path": "img.png"},
            "_wandb": {"runtime": 137061},
        }
        (wandb_dir / "wandb-summary.json").write_text(json.dumps(summary_data))

        metrics = load_metrics_from_wandb(ckpt)
        assert metrics is not None
        assert metrics["train/loss_epoch"] == 0.18
        assert metrics["val/corr"] == 0.58
        assert metrics["epoch"] == 67
        # Filtered out
        assert "_step" not in metrics
        assert "_runtime" not in metrics
        assert "val/correlation_heatmap" not in metrics
        assert "_wandb" not in metrics

    def test_returns_none_when_no_wandb(self, tmp_path):
        ckpt = tmp_path / "checkpoints" / "last.ckpt"
        ckpt.parent.mkdir()
        ckpt.touch()

        assert load_metrics_from_wandb(ckpt) is None

    def test_explicit_wandb_run_dir(self, tmp_path):
        ckpt = tmp_path / "model.ckpt"
        ckpt.touch()

        run_dir = tmp_path / "my-run"
        files_dir = run_dir / "files"
        files_dir.mkdir(parents=True)
        (files_dir / "wandb-summary.json").write_text(json.dumps({"val/loss": 0.5}))

        metrics = load_metrics_from_wandb(ckpt, wandb_run_dir=run_dir)
        assert metrics == {"val/loss": 0.5}
