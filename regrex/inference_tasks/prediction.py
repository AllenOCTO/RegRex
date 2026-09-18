"""Plain prediction task runner.

Thin artifact layer over :func:`regrex.models.prediction.predict_sequences`:
resolves task options from the Hydra config, runs the shared compute core, and
writes prediction artifacts into an explicitly supplied output directory.
"""

from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from regrex.data.base import BaseSequenceData
from regrex.models.base import BaseModel
from regrex.models.prediction import PredictionResult, predict_sequences
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

DEFAULT_BATCH_SIZE = 8
DEFAULT_PREDICTIONS_FILENAME = "predictions.pt"
DEFAULT_TABLE_FILENAME = "predictions.tsv"
DEFAULT_CONFIG_FILENAME = "predict_config.yaml"


def run_predict(
    model: BaseModel,
    seq_data: BaseSequenceData,
    cfg: DictConfig,
    output_dir: Path,
) -> PredictionResult:
    """Predict all sequences and write prediction artifacts.

    Artifacts written into ``output_dir``:

    - ``predictions.pt`` — raw ``(N, output_bins, C)`` tensor plus track names,
            species, bin size and output offset (skipped when ``predict.save_predictions=false``).
    - ``predictions.tsv`` — wide per-sequence table for scalar models, tidy long
      table (one row per sequence/bin/target) for binned models.
    - ``predict_config.yaml`` — the resolved ``predict`` options and run
      provenance.

    Args:
        model: Loaded model implementing :class:`BaseModel`.
        seq_data: Encoded sequences with optional metadata.
        cfg: Full inference config; only the ``predict`` group and ``species``
            are read.
        output_dir: Directory for saved outputs, supplied by the entry point.

    Returns:
        The :class:`PredictionResult` produced by the shared compute core.
    """
    predict_cfg = cfg.get("predict") or OmegaConf.create({})
    batch_size = int(predict_cfg.get("batch_size", DEFAULT_BATCH_SIZE))

    result = predict_sequences(
        model,
        seq_data,
        batch_size=batch_size,
        species=cfg.get("species"),
        show_progress=bool(predict_cfg.get("show_progress", True)),
    )
    logger.info(
        "Predictions: shape %s, tracks=%d, species=%s",
        tuple(result.predictions.shape),
        result.num_tracks,
        result.species,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    if bool(predict_cfg.get("save_predictions", True)):
        predictions_path = output_dir / str(predict_cfg.get("predictions_filename", DEFAULT_PREDICTIONS_FILENAME))
        torch.save(
            {
                "predictions": result.predictions,
                "target_names": result.target_names,
                "species": result.species,
                "bin_size": result.bin_size,
                "output_offset": result.output_offset,
                "model_name": result.model_name,
            },
            predictions_path,
        )
        logger.info(f"Saved predictions to {predictions_path}")

    if bool(predict_cfg.get("save_table", True)):
        table_path = output_dir / str(predict_cfg.get("table_filename", DEFAULT_TABLE_FILENAME))
        result.to_frame().to_csv(table_path, sep="\t", index=False)
        logger.info(f"Saved prediction table to {table_path}")

    config_path = output_dir / str(predict_cfg.get("config_filename", DEFAULT_CONFIG_FILENAME))
    provenance = OmegaConf.create(
        {
            "predict": OmegaConf.to_container(predict_cfg, resolve=True),
            "species": result.species,
            "model": result.model_name,
            "n_sequences": result.n_sequences,
            "output_bins": result.output_bins,
            "output_offset": result.output_offset,
            "num_tracks": result.num_tracks,
            "target_names": result.target_names,
        }
    )
    config_path.write_text(OmegaConf.to_yaml(provenance))
    logger.info(f"Saved prediction run config to {config_path}")

    return result
