"""AlphaGenome wrapper for single-organism pretraining and finetuning."""

from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import torch
import torch.nn as nn
from alphagenome_pytorch import AlphaGenome

from regrex.models.base import BaseModel, CutPoint, ModelConstraints
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

# Canonical architecture specs for the published AlphaGenome model.
# Used as defaults when configs don't specify values explicitly.
#
# The published pretrained model is trained on 1,048,576 bp (2^20 = 1 Mbp) windows.
# GenomicDataset (alphagenome_pytorch finetuning data loader) uses this as its default
# sequence_length, and the multinomial loss is computed over 8 segments of 131,072 bp.
#
# 131,072 bp (2^17) is also supported and is used for variant scoring, chromosome-level
# tiling inference, and memory-constrained settings.
ALPHAGENOME_DEFAULT_INPUT_LENGTH: int = 1_048_576  # 2^20, canonical pretraining window
ALPHAGENOME_DEFAULT_BIN_SIZE: int = 128
ALPHAGENOME_DEFAULT_OUTPUT_BINS: int = 1_048_576 // 128  # 8192 at 128 bp resolution

# Smaller window used for variant scoring and tiling inference.
ALPHAGENOME_VARIANT_SCORING_INPUT_LENGTH: int = 131_072  # 2^17

# Architectural minimum context. The transformer pair representation downsamples the
# sequence by 2048 bp (alphagenome_pytorch: pair embeddings are (B, S//2048, S//2048, C)),
# so a window below 2048 bp / 16 bins of 128 bp collapses the pair-bias grid.
ALPHAGENOME_MIN_INPUT_LENGTH: int = 2_048

# SequenceEncoder output: seven kernel-2 SAME pools give ceil(L / 128) bins of 1536
# channels at any input length (verified against the real module in
# tests/models/test_alphagenome_encoder_geometry.py). The 2048 bp minimum above belongs to
# the transformer, so it does not apply to a head attached at the encoder.
ALPHAGENOME_ENCODER_BIN_SIZE: int = 128
ALPHAGENOME_ENCODER_CHANNELS: int = 1536

# Published pretrained weights on HuggingFace Hub.
ALPHAGENOME_HF_REPO: str = "gtca/alphagenome_pytorch"
ALPHAGENOME_HF_FILES: tuple[str, ...] = (
    "model_all_folds.safetensors",  # ensemble of all folds (recommended)
    "model_fold_0.safetensors",
    "model_fold_1.safetensors",
    "model_fold_2.safetensors",
    "model_fold_3.safetensors",
)
ALPHAGENOME_HF_DEFAULT_FILE: str = "model_all_folds.safetensors"

AlphaGenomeOrganism = Literal["human", "mouse"]
# Organism names in the order of AlphaGenome's organism embedding (human = 0, mouse = 1).
ALPHAGENOME_ORGANISMS: tuple[AlphaGenomeOrganism, ...] = ("human", "mouse")
ALPHAGENOME_DEFAULT_ORGANISM: AlphaGenomeOrganism = "human"


def _organism_index(organism: str) -> int:
    """Return AlphaGenome's organism-embedding index for *organism*."""
    if organism not in ALPHAGENOME_ORGANISMS:
        msg = f"Unknown AlphaGenome organism {organism!r}; choose one of {list(ALPHAGENOME_ORGANISMS)}."
        logger.error(msg)
        raise ValueError(msg)
    return ALPHAGENOME_ORGANISMS.index(organism)


AlphaGenomePredictionSpace = Literal["experimental", "model"]
ALPHAGENOME_DEFAULT_PREDICTION_SPACE: AlphaGenomePredictionSpace = "experimental"
ALPHAGENOME_PREDICTION_SPACES: tuple[AlphaGenomePredictionSpace, ...] = ("experimental", "model")


class AlphaGenomeWrapper(BaseModel):
    """
    AlphaGenome wrapper providing a consistent interface for pretraining and finetuning.

    Wraps the `alphagenome_pytorch.AlphaGenome` model and adapts it to the
    [`BaseModel`][regrex.models.base.BaseModel] interface.

    AlphaGenome architecture
    ------------------------
    - Input: one-hot DNA of shape `(B, 131072, 4)` (NLC channels-last).
    - Trunk: CNN encoder + organism embedding + transformer tower + decoder.
    - Outputs: per-modality predictions at 1 bp and/or 128 bp resolution.

    The wrapper exposes a **primary modality** and **primary resolution** so that
    the existing training pipeline receives a plain `(B, output_bins, C)` tensor.
    For multi-modality inference use the underlying `self.model` directly.

    Parameters
    ----------
    organism
        Organism to run: `"human"` or `"mouse"`.
    primary_modality
        Modality whose output is returned from `forward` and `forward_onehot`.
        Must be one of the heads registered in the model
        (e.g. `"atac"`, `"dnase"`, `"rna_seq"`).
    primary_resolution
        Resolution in bp to extract from the modality output (1 or 128).
    input_length
        Input sequence length in base pairs.
    bin_size
        Base pairs per output bin (must equal `primary_resolution`).
    output_bins
        Number of output bins at `primary_resolution`.
    gradient_checkpointing
        Enable gradient checkpointing to reduce GPU memory usage.
    prediction_space
        Prediction space returned by both forward paths. `"experimental"`
        matches RegRex's raw BigWig target and inference contract; `"model"`
        is for losses that also scale targets into AlphaGenome model space.

    Cut points
    ----------
    `encoder`: the CNN sequence encoder trunk, `(B, ceil(L / 128), 1536)` from
    `embed()`. A head attached here takes any input length; the full-model
    `min_input_length` does not apply.
    """

    constraints = ModelConstraints("profile", min_input_length=ALPHAGENOME_MIN_INPUT_LENGTH)
    cut_points = MappingProxyType(
        {
            "encoder": CutPoint(
                bin_size=ALPHAGENOME_ENCODER_BIN_SIZE,
                channels=ALPHAGENOME_ENCODER_CHANNELS,
                constraints=ModelConstraints("profile"),
                freezing={"backbone": ("model.encoder",), "encoder": ("model.encoder",)},
            )
        }
    )

    def __init__(
        self,
        organism: AlphaGenomeOrganism = ALPHAGENOME_DEFAULT_ORGANISM,
        primary_modality: str = "atac",
        primary_resolution: int = ALPHAGENOME_DEFAULT_BIN_SIZE,
        input_length: int = ALPHAGENOME_DEFAULT_INPUT_LENGTH,
        bin_size: int = ALPHAGENOME_DEFAULT_BIN_SIZE,
        output_bins: int = ALPHAGENOME_DEFAULT_OUTPUT_BINS,
        gradient_checkpointing: bool = False,
        num_organisms: int = 2,
        prediction_space: AlphaGenomePredictionSpace = ALPHAGENOME_DEFAULT_PREDICTION_SPACE,
    ):
        """Initialize AlphaGenome wrapper.

        Args:
            organism: Organism to run: `"human"` or `"mouse"`.
            primary_modality: Modality returned from `forward` / `forward_onehot`.
            primary_resolution: Resolution in bp to extract (1 or 128).
            input_length: Input sequence length in base pairs.
            bin_size: Base pairs per output bin (should equal `primary_resolution`).
            output_bins: Number of output bins at `primary_resolution`.
            gradient_checkpointing: Enable gradient checkpointing.
            num_organisms: Number of organisms in the model (default: 2).
            prediction_space: Output space for both forward paths. `"experimental"`
                returns measured-signal units; `"model"` returns the space used
                by AlphaGenome losses after targets are scaled.
        """
        super().__init__()

        self.organism = organism
        self._organism_index = _organism_index(organism)
        self._primary_modality = primary_modality
        self._primary_resolution = primary_resolution
        self._input_length = input_length
        self._bin_size = bin_size
        self._output_bins = output_bins
        self._target_names: list[str] = []
        self._set_prediction_space(prediction_space)

        self.model = AlphaGenome(
            num_organisms=num_organisms,
            gradient_checkpointing=gradient_checkpointing,
        )

    def _set_prediction_space(self, prediction_space: AlphaGenomePredictionSpace) -> None:
        """Resolve the configured prediction space to AlphaGenome's upstream flag."""
        if prediction_space not in ALPHAGENOME_PREDICTION_SPACES:
            msg = f"prediction_space must be one of {ALPHAGENOME_PREDICTION_SPACES}, got {prediction_space!r}"
            logger.error(msg)
            raise ValueError(msg)
        self._prediction_space = prediction_space
        self._return_scaled_predictions = prediction_space == "model"

    def _get_organism_tensor(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Create a batch-sized organism index tensor."""
        return torch.full((batch_size,), self._organism_index, dtype=torch.long, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass (training path).

        Accepts integer-encoded `(B, L)` or one-hot `(B, L, 4)` input.
        Integer input is converted to one-hot using the project's canonical
        [`indices_to_onehot()`][regrex.utils.sequence_encoding.indices_to_onehot].

        Args:
            x: Input sequence tensor.
                 - Integer-encoded: `(B, L)` with values in {0..4, -1}.
                 - One-hot: `(B, L, 4)` (channels-last).

        Returns:
            torch.Tensor: Predictions `(B, output_bins, C)` for
                `primary_modality` at `primary_resolution`.
        """
        if x.dim() == 2 and x.dtype in (torch.int32, torch.int64, torch.long):
            from regrex.utils.sequence_encoding import indices_to_onehot

            x = indices_to_onehot(x)  # (B, L) -> (B, L, 4)

        if x.dim() == 3 and x.size(1) != self._input_length:
            msg = (
                f"Input sequence length {x.size(1)} does not match model's expected "
                f"input_length {self._input_length}. Use padding utilities from "
                f"regrex.utils.sequence_utils to adjust sequence length."
            )
            logger.error(msg)
            raise ValueError(msg)

        org_idx = self._get_organism_tensor(x.size(0), x.device)
        outputs = self.model(
            x.float(),
            org_idx,
            resolutions=(self._primary_resolution,),
            heads=(self._primary_modality,),
            channels_last=True,
            return_scaled_predictions=self._return_scaled_predictions,
        )
        return outputs[self._primary_modality][self._primary_resolution]

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """
        Forward pass on one-hot input (design/generation path).

        AlphaGenome expects channels-last `(B, L, 4)` input, which matches
        the project convention, so no transposition is needed.

        Parameters
        ----------
        x
            One-hot sequence, channels-last: `(B, input_length, 4)`.
        species
            Unused. Present for interface compatibility.

        Returns
        -------
        Predictions `(B, output_bins, C)` for `primary_modality`
        at `primary_resolution`.
        """
        org_idx = self._get_organism_tensor(x.size(0), x.device)
        outputs = self.model(
            x,
            org_idx,
            resolutions=(self._primary_resolution,),
            heads=(self._primary_modality,),
            channels_last=True,
            return_scaled_predictions=self._return_scaled_predictions,
        )
        return outputs[self._primary_modality][self._primary_resolution]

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
        """Number of base pairs per output bin."""
        return self._bin_size

    @property
    def output_bins(self) -> int:
        """Number of output bins (temporal dimension)."""
        return self._output_bins

    @property
    def primary_modality(self) -> str:
        """Primary modality returned from forward."""
        return self._primary_modality

    @property
    def primary_resolution(self) -> int:
        """Primary resolution in bp returned from forward."""
        return self._primary_resolution

    @property
    def prediction_space(self) -> AlphaGenomePredictionSpace:
        """Prediction space returned by both forward paths."""
        return self._prediction_space

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """
        Named groups for selective freezing during finetuning.

        Returns:
            Dict mapping group names to module path patterns for AlphaGenome:
            - `"backbone"`: Full AlphaGenome model.
            - `"encoder"`: CNN sequence encoder.
            - `"transformer"`: Transformer tower.
            - `"decoder"`: Sequence decoder.
            - `"heads"`: Output prediction heads.
        """
        return {
            "backbone": ["model"],
            "encoder": ["model.encoder"],
            "transformer": ["model.tower"],
            "decoder": ["model.decoder"],
            "heads": ["model.heads"],
        }

    def embed(self, x: torch.Tensor, at: str) -> torch.Tensor:
        """Return the encoder trunk for one-hot `x` `(B, L, 4)` as `(B, ceil(L / 128), 1536)`.

        Differentiable with respect to `x`. `at` must be `"encoder"`.
        """
        if at != "encoder":
            return super().embed(x, at)
        trunk, _ = self.model.encoder(x)  # (B, channels, input_bins), channels-first
        return trunk.transpose(1, 2)

    @property
    def receptive_field(self) -> int:
        """
        Receptive field size in base pairs.

        For AlphaGenome with default settings this is the full input length,
        since the model uses global attention.
        """
        return self._input_length

    _CHECKPOINTED_COMPONENTS = ("encoder", "tower", "decoder")

    def _checkpointed_components(self) -> dict[str, Any]:
        """alphagenome-pytorch's encoder, tower and decoder, by name, where each has its own switch."""
        return {
            name: component
            for name in self._CHECKPOINTED_COMPONENTS
            if (component := getattr(self.model, name, None)) is not None
            and hasattr(component, "gradient_checkpointing")
        }

    @property
    def gradient_checkpointing(self) -> bool:
        """Whether any of alphagenome-pytorch's encoder, tower or decoder checkpoints activations."""
        return any(bool(component.gradient_checkpointing) for component in self._checkpointed_components().values())

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        """Switch checkpointing on alphagenome-pytorch's encoder, tower and decoder."""
        for component in self._checkpointed_components().values():
            component.gradient_checkpointing = enabled
        logger.info("Gradient checkpointing %s on AlphaGenome", "enabled" if enabled else "disabled")

    def gradient_checkpointing_state(self) -> dict[str, bool]:
        """The encoder, tower and decoder switches by name, so a scoped change restores each one."""
        return {
            name: bool(component.gradient_checkpointing) for name, component in self._checkpointed_components().items()
        }

    def restore_gradient_checkpointing(self, state: object) -> None:
        """Put each component's switch back as :meth:`gradient_checkpointing_state` recorded it."""
        if not isinstance(state, dict):
            msg = f"AlphaGenome checkpointing state must be a dict of component flags; got {type(state).__name__}"
            logger.error(msg)
            raise TypeError(msg)
        components = self._checkpointed_components()
        for name, enabled in state.items():
            components[name].gradient_checkpointing = enabled
        logger.info("Restored gradient checkpointing on AlphaGenome: %s", state)

    def predict_on_sequence(
        self,
        seq: torch.Tensor,
        metadata: dict,
        species: str | None = None,
        extract_design: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """
        Convenience method for inference on sequences with automatic signal extraction.

        Args:
            seq: Input sequence tensor `(B, L, 4)` (should match input_length).
            metadata: Metadata dict from `GenomicRegionProvider.get_sequence()`.
            species: Unused (AlphaGenome organism is set at construction time).
            extract_design: If True, extract only bins for the original design region.

        Returns:
            Tuple of `(predictions, info_dict)`:
                - predictions: `(B, design_bins, C)` or `(B, output_bins, C)`.
                - info_dict: Dict with extraction details.
        """
        from regrex.utils.sequence_utils import compute_output_bin_mapping, extract_sequence_signal

        output = self.forward(seq)

        if extract_design:
            output = extract_sequence_signal(output, metadata, self._bin_size, self._input_length)

        bin_info = compute_output_bin_mapping(metadata, self._bin_size, self._output_bins, self._input_length)
        info = {
            "extracted_design": extract_design,
            "bin_mapping": bin_info,
            "metadata": metadata,
        }
        return output, info

    @classmethod
    def from_pretrained(
        cls,
        weights_path: str | Path | None = None,
        organism: AlphaGenomeOrganism = ALPHAGENOME_DEFAULT_ORGANISM,
        primary_modality: str = "atac",
        primary_resolution: int = ALPHAGENOME_DEFAULT_BIN_SIZE,
        input_length: int = ALPHAGENOME_DEFAULT_INPUT_LENGTH,
        bin_size: int = ALPHAGENOME_DEFAULT_BIN_SIZE,
        output_bins: int = ALPHAGENOME_DEFAULT_OUTPUT_BINS,
        gradient_checkpointing: bool = False,
        repo_id: str = ALPHAGENOME_HF_REPO,
        filename: str = ALPHAGENOME_HF_DEFAULT_FILE,
        cache_dir: str | Path | None = None,
        token: str | None = None,
        prediction_space: AlphaGenomePredictionSpace = ALPHAGENOME_DEFAULT_PREDICTION_SPACE,
    ) -> "AlphaGenomeWrapper":
        """
        Load a pretrained AlphaGenome model.

        Weights can be supplied as a local file path **or** downloaded from
        HuggingFace Hub.  When `weights_path` is `None` the file is fetched
        from `repo_id` via `huggingface_hub.hf_hub_download()`.

        Args:
            weights_path: Path to a local `.pt` / `.safetensors` weights
                file.  If `None`, the file is downloaded from HuggingFace Hub.
            organism: Organism to run: `"human"` or `"mouse"`.
            primary_modality: Modality returned from `forward`.
            primary_resolution: Resolution in bp returned from `forward` (1 or 128).
            input_length: Input sequence length in base pairs.
            bin_size: Base pairs per output bin.
            output_bins: Number of output bins at `primary_resolution`.
            gradient_checkpointing: Enable gradient checkpointing.
            repo_id: HuggingFace Hub repository ID.
                Default: `"gtca/alphagenome_pytorch"`.
            filename: Filename within the HF repository to download.
                Default: `"model_all_folds.safetensors"` (ensemble of all folds).
                Other options: `"model_fold_0.safetensors"` through
                `"model_fold_3.safetensors"`.
            cache_dir: Directory for caching downloaded weights.
                Passed as `local_dir` to `hf_hub_download()`.
                If `None`, uses the HuggingFace default cache
                (`~/.cache/huggingface/hub`).
            token: HuggingFace Hub token passed to
                `hf_hub_download()` for private repositories.
                If `None`, the Hub's default credentials apply.
            prediction_space: Output space for both forward paths. `"experimental"`
                matches measured signal; `"model"` requires scaled targets.

        Returns:
            AlphaGenomeWrapper with loaded pretrained weights.

        Examples:
            Download from HuggingFace Hub (default):

            >>> wrapper = AlphaGenomeWrapper.from_pretrained()

            Download a specific fold:

            >>> wrapper = AlphaGenomeWrapper.from_pretrained(
            ...     filename="model_fold_0.safetensors",
            ... )

            Load from a local file:

            >>> wrapper = AlphaGenomeWrapper.from_pretrained(
            ...     weights_path="/data/alphagenome/model_all_folds.safetensors",
            ...     primary_modality="atac",
            ... )
        """
        organism_index = _organism_index(organism)  # validate before downloading weights
        if weights_path is None:
            from huggingface_hub import hf_hub_download

            logger.info(f"Downloading AlphaGenome weights from {repo_id}/{filename}")
            hf_kwargs: dict[str, Any] = {"repo_id": repo_id, "filename": filename}
            if cache_dir is not None:
                hf_kwargs["local_dir"] = str(cache_dir)
            if token is not None:
                hf_kwargs["token"] = token
            local_path = hf_hub_download(**hf_kwargs)
            weights_path = Path(local_path)
        else:
            weights_path = Path(weights_path)

        logger.info(f"Loading pretrained AlphaGenome from {weights_path}")

        pretrained = AlphaGenome.from_pretrained(str(weights_path))
        pretrained.eval()

        # Build wrapper without re-creating the internal model
        wrapper = cls.__new__(cls)
        nn.Module.__init__(wrapper)

        wrapper.model = pretrained
        wrapper.organism = organism
        wrapper._organism_index = organism_index
        wrapper._primary_modality = primary_modality
        wrapper._primary_resolution = primary_resolution
        wrapper._input_length = input_length
        wrapper._bin_size = bin_size
        wrapper._output_bins = output_bins
        wrapper._target_names = []
        wrapper._set_prediction_space(prediction_space)

        logger.info(
            f"AlphaGenomeWrapper loaded: modality={primary_modality}, "
            f"resolution={primary_resolution}bp, organism={organism}"
        )
        return wrapper


def create_alphagenome(
    organism: AlphaGenomeOrganism = ALPHAGENOME_DEFAULT_ORGANISM,
    primary_modality: str = "atac",
    primary_resolution: int = ALPHAGENOME_DEFAULT_BIN_SIZE,
    input_length: int = ALPHAGENOME_DEFAULT_INPUT_LENGTH,
    bin_size: int = ALPHAGENOME_DEFAULT_BIN_SIZE,
    output_bins: int = ALPHAGENOME_DEFAULT_OUTPUT_BINS,
    gradient_checkpointing: bool = False,
    num_organisms: int = 2,
    # ignored kwargs injected by BaseLightningModule / Hydra
    target_names: Any = None,
    species_list: Any = None,
    prediction_space: AlphaGenomePredictionSpace = ALPHAGENOME_DEFAULT_PREDICTION_SPACE,
) -> AlphaGenomeWrapper:
    """
    Factory function for creating an `AlphaGenomeWrapper` from a Hydra config.

    This is the `_target_` for `conf/model/alphagenome.yaml`.

    Args:
        organism: Organism to run: `"human"` or `"mouse"`.
        primary_modality: Modality returned from `forward`.
        primary_resolution: Resolution in bp returned from `forward` (1 or 128).
        input_length: Input sequence length in base pairs.
        bin_size: Base pairs per output bin.
        output_bins: Number of output bins at `primary_resolution`.
        gradient_checkpointing: Enable gradient checkpointing.
        num_organisms: Number of organisms supported by the model.
        target_names: Injected by Lightning module at runtime; unused here.
        species_list: Injected by Lightning module at runtime; unused here.
        prediction_space: Output space for both forward paths.

    Returns:
        AlphaGenomeWrapper instance.
    """
    wrapper = AlphaGenomeWrapper(
        organism=organism,
        primary_modality=primary_modality,
        primary_resolution=primary_resolution,
        input_length=input_length,
        bin_size=bin_size,
        output_bins=output_bins,
        gradient_checkpointing=gradient_checkpointing,
        num_organisms=num_organisms,
        prediction_space=prediction_space,
    )

    if target_names is not None:
        target_names_list = list(target_names)
        num_tracks = len(target_names_list)
        if num_tracks > 0 and primary_modality in wrapper.model.heads:
            from alphagenome_pytorch.heads import GenomeTracksHead

            new_head = GenomeTracksHead(
                in_channels=None,
                num_tracks=num_tracks,
                resolutions=(primary_resolution,),
                num_organisms=num_organisms,
            )
            wrapper.model.heads[primary_modality] = new_head
            logger.info(f"Replaced '{primary_modality}' head with {num_tracks}-track head (was default 256 tracks)")
        wrapper.target_names = target_names_list

    return wrapper


def load_alphagenome_pretrained(
    weights_path: str | Path,
    primary_modality: str = "atac",
    input_length: int = 131_072,
    primary_resolution: int = ALPHAGENOME_DEFAULT_BIN_SIZE,
    organism: AlphaGenomeOrganism = ALPHAGENOME_DEFAULT_ORGANISM,
    track_metadata_path: str | Path | None = None,
    prediction_space: AlphaGenomePredictionSpace = ALPHAGENOME_DEFAULT_PREDICTION_SPACE,
    # ignored kwargs injected by BaseLightningModule / Hydra
    target_names: Any = None,
    species_list: Any = None,
) -> AlphaGenomeWrapper:
    """Load pretrained AlphaGenome weights and populate `target_names` from track metadata.

    This is the Hydra `_target_` for `conf/model/alphagenome_pretrained_*.yaml`.
    Unlike `AlphaGenomeWrapper.from_pretrained()`, which leaves `target_names`
    empty, this factory reads the `alphagenome_pytorch` track-metadata parquet
    and sets `target_names` to the list of track names for *primary_modality*.
    This allows the `variant_effects` inference task to correctly label output
    columns and honour `target_idx` filtering.

    `input_length` defaults to 131,072 bp (2^17) rather than the canonical
    1,048,576 bp pretraining window, which is more practical for variant scoring
    on a GPU with limited memory.

    Args:
        weights_path: Path to a local `.safetensors` or `.pt` weights file.
        primary_modality: AlphaGenome output modality (`"atac"`, `"dnase"`,
            `"chip_histone"`, `"chip_tf"`, `"cage"`, `"rna_seq"`).
        input_length: Sequence window size in bp fed to the model.
        primary_resolution: Output bin size in bp (128 by default).
        organism: Organism to run: `"human"` or `"mouse"`.
        track_metadata_path: Optional explicit path to the
            `track_metadata_human.parquet` file shipped with
            `alphagenome_pytorch`.  When `None` the file is located
            automatically via `importlib.resources`.
        prediction_space: Output space for both forward paths.
        target_names: Injected by Lightning module at runtime; unused (names come from the track metadata).
        species_list: Injected by Lightning module at runtime; unused here.

    Returns:
        `AlphaGenomeWrapper` with `target_names` populated for the
        requested modality.
    """
    import importlib.resources as ilr

    import pandas as pd

    # --- Load weights ---
    bin_size = primary_resolution
    output_bins = input_length // bin_size
    wrapper = AlphaGenomeWrapper.from_pretrained(
        weights_path=weights_path,
        primary_modality=primary_modality,
        primary_resolution=primary_resolution,
        input_length=input_length,
        bin_size=bin_size,
        output_bins=output_bins,
        organism=organism,
        prediction_space=prediction_space,
    )

    # --- Populate target_names from alphagenome_pytorch track metadata ---
    if track_metadata_path is None:
        try:
            pkg_files = ilr.files("alphagenome_pytorch")
            track_metadata_path = Path(str(pkg_files.joinpath("data/track_metadata_human.parquet")))
        except (ModuleNotFoundError, FileNotFoundError, AttributeError, TypeError) as exc:
            logger.warning("Could not locate alphagenome_pytorch track metadata: %s", exc)
            track_metadata_path = None

    if track_metadata_path is not None:
        try:
            meta = pd.read_parquet(str(track_metadata_path))
            modality_meta = (
                meta[meta["output_type"] == primary_modality].sort_values("track_index").reset_index(drop=True)
            )
            wrapper.target_names = modality_meta["track_name"].tolist()
            logger.info(
                f"Loaded {len(wrapper.target_names)} target names for "
                f"modality='{primary_modality}' from {track_metadata_path}"
            )
        except Exception as exc:
            logger.warning(
                f"Could not load AlphaGenome track metadata from "
                f"{track_metadata_path}: {exc}. target_names will be empty."
            )
    else:
        logger.warning(
            "alphagenome_pytorch track metadata not found; "
            "target_names will be empty. Install alphagenome_pytorch or "
            "pass track_metadata_path explicitly."
        )

    return wrapper
