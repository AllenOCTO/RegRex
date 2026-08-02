"""Basenji2 wrapper.

Re-implementation reference: `Cross-species regulatory sequence activity prediction
<https://doi.org/10.1371/journal.pcbi.1008050>`_ (Kelley et al. 2020).

Weights are downloaded automatically from Zenodo via ``pooch`` when
:meth:`Basenji2Wrapper.from_pretrained` is called.
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn as nn
from basenji2_pytorch import Basenji2, basenji2_params, basenji2_weights

from regrex.models.base import BaseModel
from regrex.models.enformer import load_pretrained_target_names
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

BASENJI2_DEFAULT_INPUT_LENGTH: int = 131_072
BASENJI2_DEFAULT_BIN_SIZE: int = 128
# Cropping1D(cropping=64) on the 1024-position pooled signal → 1024 - 2*64 = 896 output bins.
# (target_length=1024 in basenji2_params is the pre-crop bin count, not the final output.)
BASENJI2_DEFAULT_OUTPUT_BINS: int = 896
BASENJI2_DEFAULT_NUM_TRACKS: int = 5_313


def _basenji2_model_params(num_tracks: int) -> dict:
    """Build a Basenji2 params dict with the given output track count."""
    params = copy.deepcopy(basenji2_params["model"])
    params["head_human"] = {"name": "final", "units": num_tracks, "activation": "softplus"}
    return params


class Basenji2Wrapper(BaseModel):
    """Basenji2 wrapper providing a consistent interface with all RegRex models.

    Architecture specs (Kelley et al. 2020):
        - Input: ``(B, L)`` integer or ``(B, L, 4)`` one-hot; internally ``(B, 4, L)``
        - Output: ``(B, output_bins, C)`` = ``(B, 1024, num_tracks)``
        - ``input_length``: 131 072 bp
        - ``bin_size``: 128 bp
        - ``output_bins``: 1 024
    """

    def __init__(
        self,
        num_tracks: int = BASENJI2_DEFAULT_NUM_TRACKS,
        input_length: int = BASENJI2_DEFAULT_INPUT_LENGTH,
        bin_size: int = BASENJI2_DEFAULT_BIN_SIZE,
        output_bins: int = BASENJI2_DEFAULT_OUTPUT_BINS,
    ):
        """Initialize Basenji2Wrapper.

        Args:
            num_tracks: Number of output tracks (head size).
            input_length: Input sequence length in base pairs.
            bin_size: Base pairs per output bin.
            output_bins: Number of output bins.
        """
        super().__init__()

        self._input_length = input_length
        self._bin_size = bin_size
        self._output_bins = output_bins
        self._target_names: list[str] = []

        self.model = Basenji2(_basenji2_model_params(num_tracks))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass (training path).

        Accepts integer-encoded ``(B, L)``, channels-last one-hot ``(B, L, 4)``,
        or channels-first one-hot ``(B, 4, L)``.

        Args:
            x: Input sequence tensor.

        Returns:
            Predictions of shape ``(B, output_bins, C)``.
        """
        if x.dim() == 2 and x.dtype in (torch.int32, torch.int64, torch.long):
            from regrex.utils.sequence_encoding import indices_to_onehot

            x = indices_to_onehot(x)  # (B, L) -> (B, L, 4)

        # Channels-first (B, 4, L) from tangermeme/attribution -> channels-last for validation
        elif x.dim() == 3 and x.shape[1] == 4 and x.shape[2] != 4:
            x = x.permute(0, 2, 1)  # (B, 4, L) -> (B, L, 4)

        if x.dim() == 3 and x.size(1) != self._input_length:
            msg = (
                f"Input sequence length {x.size(1)} does not match model's expected "
                f"input_length {self._input_length}. Use padding utilities from "
                f"regrex.utils.sequence_utils to adjust sequence length."
            )
            logger.error(msg)
            raise ValueError(msg)

        # Basenji2 expects channels-first (B, 4, L)
        if x.dim() == 3 and x.size(-1) == 4:
            x = x.transpose(1, 2)  # (B, L, 4) -> (B, 4, L)

        return self.model(x)  # (B, output_bins, C)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """Forward pass on one-hot input (design/generation path).

        Gradient flow is preserved: the transpose is differentiable.

        Parameters
        ----------
        x
            Channels-last one-hot: ``(B, input_length, 4)``.
        species
            Ignored (Basenji2 is single-species). Accepted for API compatibility.

        Returns
        -------
        Predictions: ``(B, output_bins, C)``.
        """
        # (B, L, 4) -> (B, 4, L) for Basenji2; transpose preserves gradient
        x_cf = x.transpose(1, 2)
        return self.model(x_cf)

    def predict_on_sequence(
        self,
        seq: torch.Tensor,
        metadata: dict,
        species: str | None = None,
        extract_design: bool = True,
    ) -> tuple[torch.Tensor, dict]:
        """Inference on a padded sequence with optional design-region extraction.

        Args:
            seq: Input sequence ``(B, L, 4)`` matching ``input_length``.
            metadata: Metadata dict from ``GenomicRegionProvider.get_sequence()``.
            species: Ignored (Basenji2 is single-species).
            extract_design: If True, return only bins for the design region.

        Returns:
            Tuple of (predictions, info_dict).
        """
        from regrex.utils.sequence_utils import compute_output_bin_mapping, extract_sequence_signal

        output = self.forward(seq)
        if extract_design:
            output = extract_sequence_signal(output, metadata, self._bin_size)

        bin_info = compute_output_bin_mapping(metadata, self._bin_size, self._output_bins)
        info = {
            "extracted_design": extract_design,
            "bin_mapping": bin_info,
            "metadata": metadata,
        }
        return output, info

    @property
    def target_names(self) -> list[str]:
        """Names of output tracks."""
        return self._target_names

    @target_names.setter
    def target_names(self, value: list[str]) -> None:
        self._target_names = value

    @property
    def input_length(self) -> int:
        """Input sequence length in base pairs."""
        return self._input_length

    @property
    def bin_size(self) -> int:
        """Base pairs per output bin."""
        return self._bin_size

    @property
    def output_bins(self) -> int:
        """Number of output bins."""
        return self._output_bins

    @property
    def receptive_field(self) -> int:
        """Receptive field in base pairs (equals input_length for Basenji2)."""
        return self._input_length

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """Named module groups for selective freezing during finetuning.

        Returns:
            - ``"backbone"``: full Basenji2 model
            - ``"conv_tower"``: convolutional trunk
            - ``"head"``: output head
        """
        return {
            "backbone": ["model"],
            "conv_tower": ["model.model.trunk"],
            "head": ["model.model.head"],
        }

    @classmethod
    def from_pretrained(
        cls,
        targets_path: str | Path | None = None,
        input_length: int = BASENJI2_DEFAULT_INPUT_LENGTH,
        bin_size: int = BASENJI2_DEFAULT_BIN_SIZE,
        output_bins: int = BASENJI2_DEFAULT_OUTPUT_BINS,
        **kwargs,
    ) -> Basenji2Wrapper:
        """Load pretrained Basenji2 weights from Zenodo.

        Weights are downloaded and cached automatically via ``pooch``.
        Target names are loaded from the package data directory
        (``regrex/data/basenji2_targets/targets_human.tsv``).

        Args:
            targets_path: Path to the Basenji2 human targets TSV. If ``None``,
                uses the bundled file at ``regrex/data/basenji2_targets/targets_human.tsv``.
            input_length: Input sequence length in base pairs.
            bin_size: Base pairs per output bin.
            output_bins: Number of output bins.
            **kwargs: Absorbed for call-site compatibility (e.g. ``token`` from the zoo loader).

        Returns:
            Basenji2Wrapper with pretrained weights loaded.
        """
        if kwargs:
            logger.debug(f"Ignoring unused kwargs for Basenji2: {list(kwargs.keys())}")

        logger.info("Loading pretrained Basenji2 weights from Zenodo")
        weights_path = basenji2_weights()

        params = copy.deepcopy(basenji2_params["model"])
        basenji2_model = Basenji2(params)
        # weights_only=False: Zenodo-hosted state dict may contain non-tensor objects
        basenji2_model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=False))
        basenji2_model.eval()

        # Resolve targets path
        if targets_path is None:
            from importlib.resources import files

            targets_path = Path(str(files("regrex.data") / "basenji2_targets" / "targets_human.tsv"))
        else:
            targets_path = Path(targets_path)

        target_names: list[str] = []
        if targets_path.exists():
            target_names = load_pretrained_target_names(targets_path)
            logger.info(f"Loaded {len(target_names)} target names from {targets_path}")
        else:
            logger.warning(
                f"Basenji2 targets file not found: {targets_path}. "
                "Copy targets_human.tsv to regrex/data/basenji2_targets/ to enable track names."
            )

        wrapper = cls.__new__(cls)
        nn.Module.__init__(wrapper)

        wrapper.model = basenji2_model
        wrapper._input_length = input_length
        wrapper._bin_size = bin_size
        wrapper._output_bins = output_bins
        wrapper._target_names = target_names

        logger.debug(
            f"Loaded pretrained Basenji2: input_length={input_length}, "
            f"bin_size={bin_size}, output_bins={output_bins}, "
            f"num_tracks={len(target_names)}"
        )
        return wrapper


def create_basenji2(
    target_names: list[str],
    **model_config,
) -> Basenji2Wrapper:
    """Factory function to create a Basenji2Wrapper from config kwargs.

    Parameters
    ----------
    target_names
        Output track names. ``len(target_names)`` sets the head size.
    **model_config
        All other Basenji2Wrapper constructor kwargs (from Hydra config).

    Returns
    -------
    Initialized Basenji2Wrapper with target_names set.
    """
    num_tracks = len(target_names)
    logger.debug(f"Creating Basenji2 with num_tracks={num_tracks}")

    wrapper = Basenji2Wrapper(num_tracks=num_tracks, **model_config)
    wrapper.target_names = target_names
    return wrapper


def load_basenji2_from_lightning_checkpoint(
    checkpoint_path: str | Path,
    map_location: str | None = None,
) -> torch.nn.Module:
    """Load a Basenji2Wrapper from a Lightning checkpoint.

    Args:
        checkpoint_path: Path to the ``.ckpt`` file.
        map_location: Device to load weights onto (e.g. ``"cpu"``).

    Returns:
        Basenji2Wrapper with loaded weights.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
    """
    from regrex.models.lightning_module import BaseLightningModule

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        msg = f"Checkpoint not found: {checkpoint_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    logger.info(f"Loading Lightning checkpoint: {checkpoint_path}")
    checkpoint = torch.load(str(checkpoint_path), map_location=map_location, weights_only=False)

    hyper_parameters = checkpoint.get("hyper_parameters", {})
    model_config = hyper_parameters.get("model_config", {})
    if "_target_" not in model_config:
        model_config["_target_"] = "regrex.models.basenji2.create_basenji2"
        hyper_parameters["model_config"] = model_config

    lightning_module = BaseLightningModule(**hyper_parameters)
    lightning_module.load_state_dict(checkpoint["state_dict"])

    model = lightning_module.model
    model.eval()

    if hasattr(lightning_module, "target_names") and not model._target_names:
        model.target_names = lightning_module.target_names  # type: ignore[assignment,misc]
        logger.info(f"  Propagated {len(model.target_names)} target names to model")

    if not model._input_length:
        model._input_length = model_config.get("input_length", BASENJI2_DEFAULT_INPUT_LENGTH)
        model._bin_size = model_config.get("bin_size", BASENJI2_DEFAULT_BIN_SIZE)
        model._output_bins = model_config.get("output_bins", BASENJI2_DEFAULT_OUTPUT_BINS)

    logger.info(f"  Loaded {type(model).__name__} from Lightning checkpoint")
    return model
