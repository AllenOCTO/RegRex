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
from basenji2_pytorch.blocks import BasenjiFinal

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

    Supports single- and multi-species heads on a shared trunk. Multi-head mirrors
    the Enformer wrapper: ``forward`` returns a ``{species: (B, output_bins, C)}``
    dict, ``forward_onehot`` selects one species head.

    Architecture specs (Kelley et al. 2020):
        - Input: ``(B, L)`` integer or ``(B, L, 4)`` one-hot; internally ``(B, 4, L)``
        - Output: ``(B, output_bins, C)``
        - ``input_length``: 131 072 bp
        - ``bin_size``: 128 bp
        - ``output_bins``: 896 (after ``Cropping1D(64)`` on the 1024-bin trunk output)
    """

    def __init__(
        self,
        num_tracks: int | None = None,
        output_heads: dict[str, int] | None = None,
        input_length: int = BASENJI2_DEFAULT_INPUT_LENGTH,
        bin_size: int = BASENJI2_DEFAULT_BIN_SIZE,
        output_bins: int = BASENJI2_DEFAULT_OUTPUT_BINS,
    ):
        """Initialize Basenji2Wrapper.

        Args:
            num_tracks: Number of output tracks for single-head mode. Ignored
                when ``output_heads`` is provided. Defaults to the paper value
                when neither is set.
            output_heads: Mapping ``{species_name: num_tracks}``. When provided,
                the wrapper builds one ``BasenjiFinal`` head per entry on a
                shared trunk and ``forward`` returns a dict.
            input_length: Input sequence length in base pairs.
            bin_size: Base pairs per output bin.
            output_bins: Number of output bins.
        """
        super().__init__()

        self._input_length = input_length
        self._bin_size = bin_size
        self._output_bins = output_bins
        self._target_names: list[str] | dict[str, list[str]] = []

        if output_heads is None:
            if num_tracks is None:
                num_tracks = BASENJI2_DEFAULT_NUM_TRACKS
            self.output_heads = {"head": num_tracks}
            self.is_single_head = True
            self.model = Basenji2(_basenji2_model_params(num_tracks))
        else:
            if not output_heads:
                msg = "output_heads must contain at least one species"
                logger.error(msg)
                raise ValueError(msg)
            self.output_heads = dict(output_heads)
            self.is_single_head = len(self.output_heads) == 1
            # Build the trunk via a placeholder single-head Basenji2, then replace
            # the head with a per-species ModuleDict of BasenjiFinal blocks.
            placeholder_tracks = next(iter(self.output_heads.values()))
            self.model = Basenji2(_basenji2_model_params(placeholder_tracks))
            trunk_out_features = self.model.model.head.final.block[1].in_features
            self.model.model.head = nn.ModuleDict(
                {
                    species: BasenjiFinal(in_features=trunk_out_features, units=n_tracks, activation="softplus")
                    for species, n_tracks in self.output_heads.items()
                }
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:  # type: ignore[override]
        """Forward pass (training path).

        Accepts integer-encoded ``(B, L)``, channels-last one-hot ``(B, L, 4)``,
        or channels-first one-hot ``(B, 4, L)``.

        Args:
            x: Input sequence tensor.

        Returns:
            Single-head: ``(B, output_bins, C)`` tensor.
            Multi-head: ``{species: (B, output_bins, C_species)}`` dict.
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

        head = self.model.model.head
        if isinstance(head, nn.ModuleDict):
            trunk_features = self.model.model.trunk(x)  # (B, C_trunk, output_bins)
            outputs = {species: self._check_output_shape(head[species](trunk_features)) for species in head}
            if self.is_single_head:
                return next(iter(outputs.values()))
            return outputs

        return self._check_output_shape(self.model(x))  # (B, output_bins, C)

    def _check_output_shape(self, out: torch.Tensor) -> torch.Tensor:
        """Validate that a single-head output tensor has the configured bin count."""
        if out.dim() != 3 or out.size(1) != self._output_bins:
            msg = f"Expected Basenji2 head output shape (B, {self._output_bins}, C), got {tuple(out.shape)}"
            logger.error(msg)
            raise ValueError(msg)
        return out

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """Forward pass on one-hot input (design/generation path).

        Gradient flow is preserved: the transpose is differentiable.

        Parameters
        ----------
        x
            Channels-last one-hot: ``(B, input_length, 4)``.
        species
            For multi-species models, which species head to return. Required
            when ``is_single_head`` is False.

        Returns
        -------
        Predictions: ``(B, output_bins, C)``.
        """
        if not self.is_single_head:
            if species is None:
                msg = f"Multi-species Basenji2 requires 'species' argument. Available: {list(self.output_heads.keys())}"
                logger.error(msg)
                raise ValueError(msg)
            if species not in self.output_heads:
                msg = f"Species '{species}' not in model outputs. Available: {list(self.output_heads.keys())}"
                logger.error(msg)
                raise ValueError(msg)

        # (B, L, 4) -> (B, 4, L) for Basenji2; transpose preserves gradient
        x_cf = x.transpose(1, 2)
        out = self.forward(x_cf)
        if isinstance(out, dict):
            return out[species] if species is not None else next(iter(out.values()))
        return out

    def predict_on_sequence(
        self,
        seq: torch.Tensor,
        metadata: dict,
        species: str | None = None,
        extract_design: bool = True,
    ) -> tuple[torch.Tensor | dict[str, torch.Tensor], dict]:
        """Inference on a padded sequence with optional design-region extraction.

        Args:
            seq: Input sequence ``(B, L, 4)`` matching ``input_length``.
            metadata: Metadata dict from ``GenomicRegionProvider.get_sequence()``.
            species: For multi-species models, which species head to return
                (``None`` returns all species as a dict).
            extract_design: If True, return only bins for the design region.

        Returns:
            Tuple of (predictions, info_dict).
        """
        from regrex.utils.sequence_utils import compute_output_bin_mapping, extract_sequence_signal

        output = self.forward(seq)
        if isinstance(output, dict) and species is not None:
            output = output[species]

        if extract_design:
            if isinstance(output, dict):
                output = {sp: extract_sequence_signal(t, metadata, self._bin_size) for sp, t in output.items()}
            else:
                output = extract_sequence_signal(output, metadata, self._bin_size)

        bin_info = compute_output_bin_mapping(metadata, self._bin_size, self._output_bins)
        info = {
            "extracted_design": extract_design,
            "bin_mapping": bin_info,
            "metadata": metadata,
        }
        return output, info

    @property
    def target_names(self) -> list[str] | dict[str, list[str]]:
        """Names of output tracks (list for single-head, per-species dict for multi-head)."""
        return self._target_names

    @target_names.setter
    def target_names(self, value: list[str] | dict[str, list[str]]) -> None:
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
    target_names: list[str] | dict[str, list[str]],
    species_list: list[str] | None = None,
    **model_config,
) -> Basenji2Wrapper:
    """Factory function to create a Basenji2Wrapper from config kwargs.

    Parameters
    ----------
    target_names
        Track names. ``list`` for single-species; ``dict[species, list]`` for
        multi-species. Sizes each head.
    species_list
        Species to build heads for. Inferred from ``target_names`` if omitted.
        For single-species mode (``target_names`` is a list), the head is
        always named ``"head"`` for checkpoint stability.
    **model_config
        All other Basenji2Wrapper constructor kwargs (from Hydra config).

    Returns
    -------
    Initialized Basenji2Wrapper with output heads and target_names set.
    """
    if species_list is None:
        species_list = list(target_names.keys()) if isinstance(target_names, dict) else ["head"]

    if isinstance(target_names, dict):
        missing_species = set(species_list) - set(target_names.keys())
        if missing_species:
            msg = f"Species in species_list not found in target_names: {missing_species}"
            logger.error(msg)
            raise ValueError(msg)
        output_heads = {species: len(target_names[species]) for species in species_list}
    else:
        single_head_name = "head"
        if len(species_list) > 1:
            msg = f"target_names must be a dict for multi-species mode (species_list={species_list})"
            logger.error(msg)
            raise ValueError(msg)
        if species_list and species_list[0] != single_head_name:
            logger.warning(
                f"Single-species Basenji2 with species_list={species_list} uses head name "
                f"'{single_head_name}' for checkpoint compatibility."
            )
        output_heads = {single_head_name: len(target_names)}

    logger.debug(f"Creating Basenji2 with output_heads={output_heads}")

    wrapper = Basenji2Wrapper(output_heads=output_heads, **model_config)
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
