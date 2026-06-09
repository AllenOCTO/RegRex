"""Evaluation dispatcher."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from omegaconf import DictConfig

from enhancerdesigner.evaluation.manifest import load_validated_enhancer_entry
from enhancerdesigner.evaluation.validated_enhancers import run_validated_enhancer_eval
from enhancerdesigner.models import load_model
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def run_evaluation(cfg: DictConfig) -> pd.DataFrame:
    """Run all manifest entries configured in ``cfg``."""
    entries_cfg = cfg.manifest.entries
    summary_frames: list[pd.DataFrame] = []

    for entry_cfg in entries_cfg:
        entry_type = str(entry_cfg.get("entry_type"))
        if entry_type != "validated_enhancer_eval":
            msg = f"Unsupported evaluation entry_type: {entry_type}"
            logger.error(msg)
            raise ValueError(msg)

        model_name = str(entry_cfg.model)
        logger.info("Loading model '%s'", model_name)
        model = load_model(model_name, device=cfg.get("device", "cpu"))

        entry = load_validated_enhancer_entry(entry_cfg=entry_cfg, model=model)
        result = run_validated_enhancer_eval(entry=entry, model=model, cfg=cfg)
        summary_frames.append(result.summary_table)

    summary_df = pd.concat(summary_frames, ignore_index=True) if summary_frames else pd.DataFrame()
    output_dir = Path(str(cfg.get("output_dir", Path.cwd())))
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_parquet(output_dir / "validated_enhancers__summary.parquet", index=False)
    return summary_df
