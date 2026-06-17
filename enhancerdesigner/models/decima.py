"""Decima wrapper — gene expression prediction across pseudobulks using gReLU Borzoi + gene mask."""

from pathlib import Path

import torch
import torch.nn as nn

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import indices_to_onehot

logger = setup_logger(__name__)

# Canonical architecture constants for the published Decima model.
# All call sites should prefer config-provided values over these.
DECIMA_DEFAULT_INPUT_LENGTH: int = 524_288
DECIMA_DEFAULT_N_TASKS: int = 8_856  # Number of pseudobulks in the published model

# gReLU BorzoiModel kwargs that reproduce the architecture used to train Decima.
# norm_kwargs is required for grelu>=1.0.7 compatibility.
_DECIMA_BORZOI_KWARGS: dict = {
    "crop_len": 5120,
    "n_tasks": 7611,
    "stem_channels": 512,
    "stem_kernel_size": 15,
    "init_channels": 608,
    "n_conv": 7,
    "kernel_size": 5,
    "n_transformers": 8,
    "key_len": 64,
    "value_len": 192,
    "pos_dropout": 0.0,
    "attn_dropout": 0.0,
    "n_heads": 8,
    "n_pos_features": 32,
    "norm_kwargs": {"eps": 1e-5},
    "act_func": "gelu",
    "final_act_func": None,
    "final_pool_func": None,
}


class DecimaWrapper(BaseModel):
    """
    Decima: gene expression prediction across pseudobulks.

    Built on gReLU's Borzoi trunk with an additional gene mask input channel.
    Predicts log(1 + CPM) pseudobulk expression for the gene of interest.

    The architecture extends the published Borzoi model by:
    - Expanding the first conv layer from 4 to 5 input channels (one-hot + gene mask).
    - Replacing the Borzoi head with global average pooling followed by a linear
      projection from 1,920 channels to ``n_tasks`` pseudobulks.

    Input convention
    ----------------
    Sequences: ``(B, L)`` integer-encoded or ``(B, L, 4)`` one-hot (channels-last).
    Gene mask: optional ``(B, L)`` binary float tensor — 1 at gene body positions,
    0 elsewhere.  When ``mask=True`` and no mask is given, defaults to all zeros.

    Output convention
    -----------------
    ``(B, 1, n_tasks)`` — single bin (global average pool), ``n_tasks`` pseudobulks.

    Inherits from :class:`~enhancerdesigner.models.base.BaseModel` to satisfy the
    common model API.
    """

    def __init__(
        self,
        n_tasks: int,
        mask: bool = True,
        input_length: int = DECIMA_DEFAULT_INPUT_LENGTH,
        target_names: list[str] | None = None,
    ) -> None:
        """Initialize DecimaWrapper.

        Args:
            n_tasks: Number of output pseudobulks.
            mask: Whether the model uses a binary gene mask input channel.
            input_length: Input sequence length in base pairs.
            target_names: Names of the output pseudobulks. Optional; can be set later.
        """
        super().__init__()

        from grelu.model.heads import ConvHead
        from grelu.model.models import BorzoiModel

        borzoi_model = BorzoiModel(**_DECIMA_BORZOI_KWARGS)
        self.embedding: nn.Module = borzoi_model.embedding

        self.head: nn.Module = ConvHead(n_tasks=n_tasks, in_channels=1920, pool_func="avg")

        self.mask = mask
        if self.mask:
            # Expand the first conv layer from 4 → 5 input channels to accommodate
            # the binary gene mask.  The new channel's weights are randomly initialised;
            # Borzoi weights in channels 0-3 are preserved.
            original_weight = self.embedding.conv_tower.blocks[0].conv.weight  # (512, 4, 15)
            mask_init = nn.Conv1d(5, 512, kernel_size=(15,), stride=(1,), padding="same")
            new_weight = nn.Parameter(torch.cat([original_weight, mask_init.weight[:, [-1], :]], dim=1))  # (512, 5, 15)
            self.embedding.conv_tower.blocks[0].conv.weight = new_weight

        self._n_tasks = n_tasks
        self._input_length = input_length
        self._target_names: list[str] = target_names or []

    def _build_input(self, x: torch.Tensor, gene_mask: torch.Tensor | None) -> torch.Tensor:
        """Combine one-hot sequence and optional gene mask into model input.

        Args:
            x: One-hot sequence ``(B, L, 4)`` channels-last.
            gene_mask: Binary mask ``(B, L)`` or None.

        Returns:
            Channels-first tensor ``(B, 4, L)`` without mask, or ``(B, 5, L)`` with mask.
        """
        # (B, L, 4) -> (B, 4, L)
        x = x.transpose(1, 2)

        if self.mask:
            if gene_mask is None:
                # Zero mask: model sees no gene body annotation.
                gene_mask = torch.zeros(x.shape[0], 1, x.shape[2], dtype=x.dtype, device=x.device)
            else:
                # (B, L) -> (B, 1, L), cast to float to match sequence dtype
                gene_mask = gene_mask.unsqueeze(1).to(dtype=x.dtype)
            x = torch.cat([x, gene_mask], dim=1)  # (B, 5, L)

        return x

    def forward(self, x: torch.Tensor, gene_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Forward pass (training path).

        Args:
            x: Integer-encoded ``(B, L)`` or one-hot ``(B, L, 4)`` sequence.
            gene_mask: Binary gene mask ``(B, L)`` — 1 at gene positions.

        Returns:
            Predictions of shape ``(B, 1, n_tasks)``.
        """
        if x.dim() == 2 and x.dtype in (torch.int32, torch.int64, torch.long):
            x = indices_to_onehot(x)  # (B, L) -> (B, L, 4)

        x = self._build_input(x, gene_mask)  # (B, 4|5, L)
        x = self.embedding(x)  # (B, 1920, L')
        x = self.head(x)  # (B, n_tasks, 1)

        # Normalise to (B, 1, n_tasks) to match output convention (B, output_bins, num_tracks)
        if x.dim() == 3:
            return x.transpose(1, 2)
        return x.unsqueeze(1)  # (B, n_tasks) -> (B, 1, n_tasks)

    def forward_onehot(
        self, x: torch.Tensor, species: str | None = None, **kwargs: torch.Tensor | None
    ) -> torch.Tensor:
        """Forward pass on one-hot input (design/generation path).

        Gradient flow is preserved through the sequence tensor ``x`` so that
        gradient-based design methods (e.g. Ledidi) can optimise through the model.

        The ``species`` parameter is accepted for interface compatibility with other
        model wrappers but is unused by Decima.  Pass ``gene_mask`` as a keyword
        argument instead.

        Args:
            x: One-hot sequence ``(B, L, 4)`` channels-last.
            species: Ignored.  Present for ``BaseModel`` interface compatibility.
            **kwargs: Accepts ``gene_mask`` — binary gene mask ``(B, L)``.

        Returns:
            Predictions of shape ``(B, 1, n_tasks)``.
        """
        gene_mask: torch.Tensor | None = kwargs.get("gene_mask", None)
        x = self._build_input(x, gene_mask)  # (B, 4|5, L)
        x = self.embedding(x)  # (B, 1920, L')
        x = self.head(x)  # (B, n_tasks, 1)

        if x.dim() == 3:
            return x.transpose(1, 2)
        return x.unsqueeze(1)

    @property
    def target_names(self) -> list[str]:
        """Names of output pseudobulks."""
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
        """Base pairs per output bin.

        Decima applies global average pooling, so there is a single bin
        spanning the full input length.
        """
        return self._input_length

    @property
    def output_bins(self) -> int:
        """Number of output bins.

        Decima applies global average pooling, so output_bins is always 1.
        """
        return 1

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """Named module groups for selective freezing during fine-tuning.

        Returns:
            Dict mapping group names to module path prefixes:

            - ``"backbone"``: Full gReLU Borzoi trunk.
            - ``"conv_tower"``: Early convolutional layers.
            - ``"transformer"``: Transformer layers.
            - ``"head"``: Output ConvHead.
        """
        return {
            "backbone": ["embedding"],
            "conv_tower": ["embedding.conv_tower"],
            "transformer": ["embedding.transformer_tower"],
            "head": ["head"],
        }

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        n_tasks: int = DECIMA_DEFAULT_N_TASKS,
        input_length: int = DECIMA_DEFAULT_INPUT_LENGTH,
        mask: bool = True,
        filename: str = "rep0.ckpt",
        token: str | None = None,
        **kwargs,
    ) -> "DecimaWrapper":
        """Load pretrained Decima weights from a HuggingFace Hub repository.

        Args:
            model_name: HuggingFace repository ID (e.g. ``"ArcInstitute/decima"``).
            n_tasks: Number of output pseudobulks. Default: 8,856.
            input_length: Input sequence length in base pairs.
            mask: Whether the model uses a gene mask channel.
            filename: Checkpoint filename in the HuggingFace repo.
            token: HuggingFace token for private model access.
            **kwargs: Ignored; present for interface compatibility.

        Returns:
            DecimaWrapper with pretrained weights loaded.
        """
        from huggingface_hub import hf_hub_download

        if kwargs:
            logger.debug(f"Ignoring unused kwargs for Decima: {list(kwargs.keys())}")

        # Allow filename to be an absolute/relative local path; otherwise download from HF.
        local_path = Path(filename)
        if local_path.exists():
            ckpt_path = str(local_path)
            logger.info(f"Loading Decima weights from local path: {ckpt_path}")
        else:
            from huggingface_hub import hf_hub_download

            logger.info(f"Downloading Decima weights from {model_name}/{filename}")
            ckpt_path = hf_hub_download(repo_id=model_name, filename=filename, token=token)

        wrapper = cls(n_tasks=n_tasks, mask=mask, input_length=input_length)

        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        # Strip PyTorch Lightning 'model.' prefix produced by LightningModel wrappers
        # (Genentech's Decima checkpoints store weights as model.embedding.* / model.head.*)
        if any(k.startswith("model.") for k in state_dict):
            state_dict = {k[len("model.") :]: v for k, v in state_dict.items() if k.startswith("model.")}

        wrapper.load_state_dict(state_dict)
        logger.info(f"Loaded pretrained Decima from {model_name}")
        return wrapper


def create_decima(
    target_names: list[str] | None,
    n_tasks: int | None = None,
    mask: bool = True,
    input_length: int = DECIMA_DEFAULT_INPUT_LENGTH,
) -> DecimaWrapper:
    """Create a :class:`DecimaWrapper` from Hydra config parameters.

    Args:
        target_names: Names of the output pseudobulks. Used to derive ``n_tasks``
            when ``n_tasks`` is not provided explicitly.
        n_tasks: Number of output tasks. If None, derived from ``len(target_names)``.
        mask: Whether to use a gene mask input channel.
        input_length: Input sequence length in base pairs.

    Returns:
        DecimaWrapper instance.

    Raises:
        ValueError: If neither ``target_names`` nor ``n_tasks`` is provided.
    """
    if n_tasks is None:
        if target_names is None:
            msg = "Either 'n_tasks' or 'target_names' must be provided to create_decima."
            logger.error(msg)
            raise ValueError(msg)
        n_tasks = len(target_names)

    return DecimaWrapper(
        n_tasks=n_tasks,
        mask=mask,
        input_length=input_length,
        target_names=target_names,
    )
