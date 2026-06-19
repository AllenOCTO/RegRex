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
    pretrained_borzoi: str | None = None,
    **kwargs: object,
) -> "DecimaWrapper":
    """Create a :class:`DecimaWrapper` from Hydra config parameters.

    Args:
        target_names: Names of the output pseudobulks. Used to derive ``n_tasks``
            when ``n_tasks`` is not provided explicitly.
        n_tasks: Number of output tasks. If None, derived from ``len(target_names)``.
        mask: Whether to use a gene mask input channel.
        input_length: Input sequence length in base pairs.
        pretrained_borzoi: Optional HuggingFace repo ID (e.g.
            ``"johahi/borzoi-replicate-0"``) or local path to a Borzoi
            checkpoint.  When provided, the Borzoi trunk weights (embedding +
            conv tower + transformer) are loaded before training.  The output
            head and the gene-mask input channel remain randomly initialised.
            If ``None`` (default) the model starts from random initialisation.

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

    wrapper = DecimaWrapper(
        n_tasks=n_tasks,
        mask=mask,
        input_length=input_length,
        target_names=target_names,
    )

    if pretrained_borzoi is not None:
        _load_borzoi_trunk(wrapper, pretrained_borzoi)

    return wrapper


def _load_borzoi_trunk(wrapper: "DecimaWrapper", source: str) -> None:
    """Load pretrained Borzoi trunk weights into a DecimaWrapper in-place.

    Loads the embedding and transformer weights from a pretrained Borzoi
    checkpoint, skipping the original output head (different shape) and
    preserving the randomly initialised gene-mask input channel.

    Args:
        wrapper: DecimaWrapper to load weights into.
        source: HuggingFace repo ID (e.g. ``"johahi/borzoi-replicate-0"``) or
            local path to a ``.pt`` / ``.ckpt`` checkpoint file.
    """
    from pathlib import Path

    source_path = Path(source)
    if source_path.exists():
        ckpt_path = str(source_path)
        logger.info("Loading pretrained Borzoi trunk from local path: %s", ckpt_path)
    else:
        from huggingface_hub import hf_hub_download

        logger.info("Downloading pretrained Borzoi trunk from HuggingFace: %s", source)
        # Try safetensors first (preferred), fall back to pytorch_model.bin
        for filename in ("model.safetensors", "pytorch_model.bin", "model.pt"):
            try:
                ckpt_path = hf_hub_download(repo_id=source, filename=filename)
                break
            except Exception:
                continue
        else:
            msg = f"Could not find a checkpoint file in HuggingFace repo '{source}'"
            logger.error(msg)
            raise FileNotFoundError(msg)

    if ckpt_path.endswith(".safetensors"):
        from safetensors.torch import load_file

        state_dict = load_file(ckpt_path, device="cpu")
    else:
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]  # type: ignore[assignment]
    # Strip Lightning module prefix if present
    state_dict = {k.removeprefix("model."): v for k, v in state_dict.items()}

    # Build the set of keys present in our wrapper's embedding
    wrapper_state = wrapper.state_dict()
    loaded, skipped = 0, 0
    update: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k not in wrapper_state:
            skipped += 1
            continue
        wrapper_shape = wrapper_state[k].shape
        if v.shape != wrapper_shape:
            # Gene-mask channel expansion: first conv weight differs (512,5,15) vs (512,4,15)
            # Keep the Borzoi weights for channels 0-3, leave channel 4 as-is.
            if v.shape[:-3] == wrapper_shape[:-3] and wrapper_shape[1] == v.shape[1] + 1:
                padded = torch.cat(
                    [v, wrapper_state[k][:, [-1], :]],  # keep random init for mask channel
                    dim=1,
                )
                update[k] = padded
                loaded += 1
            else:
                logger.debug("Skipping '%s': shape mismatch %s vs %s", k, v.shape, wrapper_shape)
                skipped += 1
        else:
            update[k] = v
            loaded += 1

    wrapper.load_state_dict(update, strict=False)
    logger.info(
        "Loaded %d Borzoi trunk weights into DecimaWrapper (skipped %d, e.g. output head)",
        loaded,
        skipped,
    )


# ---------------------------------------------------------------------------
# Shared utilities for Enformer/AlphaGenome Decima variants
# ---------------------------------------------------------------------------

# Both Enformer and AlphaGenome use 3,072-dimensional 128 bp-resolution trunk
# embeddings (2 × 1,536 hidden dim after the final pointwise layer).
_TRUNK_EMBED_DIM: int = 3_072

# Canonical input lengths — can be overridden via config.
ENFORMER_DECIMA_DEFAULT_INPUT_LENGTH: int = 196_608
ALPHAGENOME_DECIMA_DEFAULT_INPUT_LENGTH: int = 1_048_576  # AlphaGenome canonical window


class _DecimaStyleHead(nn.Module):
    """Global average pool over T bins + linear projection.

    Accepts channels-last trunk output ``(B, T, in_features)`` produced by
    :class:`EnformerDecimaWrapper` and :class:`AlphaGenomeDecimaWrapper`,
    and returns ``(B, 1, n_tasks)`` matching the project output convention.
    """

    def __init__(self, in_features: int, n_tasks: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, n_tasks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pool and project trunk embedding.

        Args:
            x: Trunk embedding ``(B, T, in_features)`` channels-last.

        Returns:
            Predictions ``(B, 1, n_tasks)``.
        """
        x = x.mean(dim=1)  # (B, in_features)
        x = self.linear(x)  # (B, n_tasks)
        return x.unsqueeze(1)  # (B, 1, n_tasks)


def _expand_input_conv_for_mask(conv: nn.Conv1d) -> None:
    """Expand a Conv1d from 4 → 5 input channels in-place for the gene mask.

    Preserves pretrained weights for channels 0–3 and initialises the new
    mask channel (index 4) to zeros, so the model initially ignores the mask
    and learns to use it during training.

    Args:
        conv: Conv1d layer with 4 input channels to expand in-place.
    """
    original_weight = conv.weight  # nn.Parameter (out, 4, kernel)
    zero_channel = torch.zeros(
        original_weight.shape[0],
        1,
        original_weight.shape[2],
        dtype=original_weight.dtype,
        device=original_weight.device,
    )
    # Replace the weight parameter; PyTorch uses self.weight directly in F.conv1d,
    # so the stored in_channels attribute becoming stale does not affect inference.
    conv.weight = nn.Parameter(torch.cat([original_weight.data, zero_channel], dim=1))


# ---------------------------------------------------------------------------
# EnformerDecimaWrapper
# ---------------------------------------------------------------------------


class EnformerDecimaWrapper(BaseModel):
    """Decima-style gene expression model backed by Enformer.

    Replaces the Enformer output head with :class:`_DecimaStyleHead` (global
    average pool + linear).  Optionally expands ``stem[0]`` (the first
    ``Conv1d``) from 4 → 5 input channels to accept a binary gene mask.

    Architecture notes
    ------------------
    - Enformer trunk: ``stem → conv_tower → transformer → crop → final_pointwise``
      produces ``(B, 896, 3072)`` channels-last embeddings at 128 bp/bin.
    - The output head pools over all 896 bins and projects to ``n_tasks``.
    - Enformer is designed for 196,608 bp context windows.  Training on
      longer windows requires a new zarr built with that window size.

    Input convention
    ----------------
    Sequences: ``(B, L)`` integer-encoded or ``(B, L, 4)`` one-hot (channels-last).
    Gene mask: optional ``(B, L)`` binary float tensor — 1 at gene body positions.

    Output convention
    -----------------
    ``(B, 1, n_tasks)`` — single bin (global avg pool), ``n_tasks`` pseudobulks.
    """

    def __init__(
        self,
        n_tasks: int,
        mask: bool = True,
        input_length: int = ENFORMER_DECIMA_DEFAULT_INPUT_LENGTH,
        target_names: list[str] | None = None,
    ) -> None:
        """Initialize EnformerDecimaWrapper.

        Args:
            n_tasks: Number of output pseudobulks.
            mask: Whether to use a binary gene mask input channel.
            input_length: Input sequence length in base pairs.
            target_names: Names of the output pseudobulks. Optional.
        """
        super().__init__()

        from enformer_pytorch import Enformer

        # Build Enformer.  The placeholder output head (1 track) is discarded —
        # only the trunk is used.  output_heads is required by the constructor.
        self.model = Enformer.from_hparams(
            dim=1536,
            depth=11,
            heads=8,
            output_heads={"human": 1},
            dropout_rate=0.4,
        )
        # _heads are never called (we use return_only_embeddings=True); removing them
        # prevents DDP from complaining about unused parameters.
        del self.model._heads

        self.head = _DecimaStyleHead(_TRUNK_EMBED_DIM, n_tasks)
        self.mask = mask

        if self.mask:
            # model.stem[0] is Conv1d(4, 768, kernel_size=15, padding=7);
            # _trunk[0] = Rearrange('b n d -> b d n') handles channels-last → first,
            # so concatenating the mask in channels-last format is sufficient.
            _expand_input_conv_for_mask(self.model.stem[0])

        self._n_tasks = n_tasks
        self._input_length = input_length
        self._target_names: list[str] = target_names or []

    def _build_input(self, x: torch.Tensor, gene_mask: torch.Tensor | None) -> torch.Tensor:
        """Attach gene mask as 5th channel (channels-last).

        Args:
            x: One-hot sequence ``(B, L, 4)`` channels-last.
            gene_mask: Binary mask ``(B, L)`` or None.

        Returns:
            ``(B, L, 4)`` without mask, or ``(B, L, 5)`` with mask.
        """
        if not self.mask:
            return x
        if gene_mask is None:
            gene_mask = torch.zeros(x.shape[0], x.shape[1], 1, dtype=x.dtype, device=x.device)
        else:
            gene_mask = gene_mask.unsqueeze(2).to(dtype=x.dtype)  # (B, L, 1)
        return torch.cat([x, gene_mask], dim=2)  # (B, L, 5)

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
        x = self._build_input(x, gene_mask)  # (B, L, 4|5)
        emb = self.model(x, return_only_embeddings=True)  # (B, 896, 3072)
        return self.head(emb)  # (B, 1, n_tasks)

    def forward_onehot(
        self, x: torch.Tensor, species: str | None = None, **kwargs: torch.Tensor | None
    ) -> torch.Tensor:
        """Forward pass on one-hot input (design/generation path).

        Gradient flow is preserved through ``x`` for gradient-based design.

        Args:
            x: One-hot sequence ``(B, L, 4)`` channels-last.
            species: Ignored.  Present for interface compatibility.
            **kwargs: Accepts ``gene_mask`` — binary gene mask ``(B, L)``.

        Returns:
            Predictions of shape ``(B, 1, n_tasks)``.
        """
        gene_mask: torch.Tensor | None = kwargs.get("gene_mask", None)
        x = self._build_input(x, gene_mask)
        emb = self.model(x, return_only_embeddings=True)
        return self.head(emb)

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
        """Base pairs per output bin (global pool → single bin spanning full input)."""
        return self._input_length

    @property
    def output_bins(self) -> int:
        """Number of output bins (always 1 — global average pool)."""
        return 1

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """Named module groups for selective freezing.

        Returns:
            - ``"backbone"``: Full Enformer trunk.
            - ``"conv_tower"``: Stem + dilated conv tower.
            - ``"transformer"``: Transformer layers.
            - ``"head"``: Output head (linear projection).
        """
        return {
            "backbone": [
                "model.stem",
                "model.conv_tower",
                "model.transformer",
                "model.crop_final",
                "model.final_pointwise",
            ],
            "conv_tower": ["model.stem", "model.conv_tower"],
            "transformer": ["model.transformer"],
            "head": ["head"],
        }


# ---------------------------------------------------------------------------
# AlphaGenomeDecimaWrapper
# ---------------------------------------------------------------------------


class AlphaGenomeDecimaWrapper(BaseModel):
    """Decima-style gene expression model backed by AlphaGenome.

    Replaces the AlphaGenome output heads with :class:`_DecimaStyleHead`
    (global average pool + linear) applied to the 128 bp-resolution trunk
    embeddings.  Optionally expands ``encoder.dna_embedder.conv1`` (the first
    ``Conv1d``) from 4 → 5 input channels to accept a binary gene mask.

    Architecture notes
    ------------------
    - AlphaGenome trunk: ``encoder → organism_embed → tower → decoder``
      produces ``embeddings_128bp: (B, T, 3072)``.
    - ``T = input_length // 128`` bins (e.g. 4096 for 524,288 bp input).
    - The output head pools over all T bins and projects to ``n_tasks``.
    - AlphaGenome's canonical training window is 1,048,576 bp.  Using
      524,288 bp (matching the Decima zarr format) works but may underuse
      the model's long-range capacity.

    Input convention
    ----------------
    Sequences: ``(B, L)`` integer-encoded or ``(B, L, 4)`` one-hot (channels-last).
    Gene mask: optional ``(B, L)`` binary float tensor — 1 at gene body positions.

    Output convention
    -----------------
    ``(B, 1, n_tasks)`` — single bin (global avg pool), ``n_tasks`` pseudobulks.
    """

    def __init__(
        self,
        n_tasks: int,
        mask: bool = True,
        input_length: int = ALPHAGENOME_DECIMA_DEFAULT_INPUT_LENGTH,
        organism_index: int = 0,
        target_names: list[str] | None = None,
        gradient_checkpointing: bool = True,
    ) -> None:
        """Initialize AlphaGenomeDecimaWrapper.

        Args:
            n_tasks: Number of output pseudobulks.
            mask: Whether to use a binary gene mask input channel.
            input_length: Input sequence length in base pairs.
            organism_index: Organism index passed to AlphaGenome (0 = human, 1 = mouse).
            target_names: Names of the output pseudobulks. Optional.
            gradient_checkpointing: Enable gradient checkpointing in encoder/tower/decoder
                to trade compute for memory.  Strongly recommended for 1 Mbp inputs.
        """
        super().__init__()

        from alphagenome_pytorch import AlphaGenome

        self.model = AlphaGenome(num_organisms=2, gradient_checkpointing=gradient_checkpointing)
        self.head = _DecimaStyleHead(_TRUNK_EMBED_DIM, n_tasks)
        self.mask = mask
        self.organism_index = organism_index

        if self.mask:
            # encoder.forward starts with x.transpose(1,2): (B,L,4|5) → (B,4|5,L),
            # so concatenating the mask in channels-last format is sufficient.
            _expand_input_conv_for_mask(self.model.encoder.dna_embedder.conv1)

        self._n_tasks = n_tasks
        self._input_length = input_length
        self._target_names: list[str] = target_names or []

    def _build_input(self, x: torch.Tensor, gene_mask: torch.Tensor | None) -> torch.Tensor:
        """Attach gene mask as 5th channel (channels-last).

        Args:
            x: One-hot sequence ``(B, L, 4)`` channels-last.
            gene_mask: Binary mask ``(B, L)`` or None.

        Returns:
            ``(B, L, 4)`` without mask, or ``(B, L, 5)`` with mask.
        """
        if not self.mask:
            return x
        if gene_mask is None:
            gene_mask = torch.zeros(x.shape[0], x.shape[1], 1, dtype=x.dtype, device=x.device)
        else:
            gene_mask = gene_mask.unsqueeze(2).to(dtype=x.dtype)  # (B, L, 1)
        return torch.cat([x, gene_mask], dim=2)  # (B, L, 5)

    def _get_org_tensor(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Create a batch-sized organism index tensor."""
        return torch.full((batch_size,), self.organism_index, dtype=torch.long, device=device)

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
        x = self._build_input(x, gene_mask)  # (B, L, 4|5)
        org_idx = self._get_org_tensor(x.shape[0], x.device)
        out = self.model(
            x,
            org_idx,
            embeddings_only=True,
            return_embeddings=True,
            channels_last=True,
        )
        return self.head(out["embeddings_128bp"])  # (B, 1, n_tasks)

    def forward_onehot(
        self, x: torch.Tensor, species: str | None = None, **kwargs: torch.Tensor | None
    ) -> torch.Tensor:
        """Forward pass on one-hot input (design/generation path).

        Gradient flow is preserved through ``x`` for gradient-based design.

        Args:
            x: One-hot sequence ``(B, L, 4)`` channels-last.
            species: Ignored.  Present for interface compatibility.
            **kwargs: Accepts ``gene_mask`` — binary gene mask ``(B, L)``.

        Returns:
            Predictions of shape ``(B, 1, n_tasks)``.
        """
        gene_mask: torch.Tensor | None = kwargs.get("gene_mask", None)
        x = self._build_input(x, gene_mask)
        org_idx = self._get_org_tensor(x.shape[0], x.device)
        out = self.model(
            x,
            org_idx,
            embeddings_only=True,
            return_embeddings=True,
            channels_last=True,
        )
        return self.head(out["embeddings_128bp"])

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
        """Base pairs per output bin (global pool → single bin spanning full input)."""
        return self._input_length

    @property
    def output_bins(self) -> int:
        """Number of output bins (always 1 — global average pool)."""
        return 1

    @property
    def freezing_structure(self) -> dict[str, list[str]]:
        """Named module groups for selective freezing.

        Returns:
            - ``"backbone"``: Full AlphaGenome trunk.
            - ``"conv_tower"``: CNN encoder.
            - ``"transformer"``: Transformer tower.
            - ``"head"``: Output head (linear projection).
        """
        return {
            "backbone": [
                "model.encoder",
                "model.organism_embed",
                "model.tower",
                "model.decoder",
            ],
            "conv_tower": ["model.encoder"],
            "transformer": ["model.tower"],
            "head": ["head"],
        }


# ---------------------------------------------------------------------------
# Hydra factory functions
# ---------------------------------------------------------------------------


def create_enformer_decima(
    target_names: list[str] | None,
    n_tasks: int | None = None,
    mask: bool = True,
    input_length: int = ENFORMER_DECIMA_DEFAULT_INPUT_LENGTH,
    pretrained_enformer: str | None = None,
    **kwargs: object,
) -> "EnformerDecimaWrapper":
    """Create an :class:`EnformerDecimaWrapper` from Hydra config parameters.

    Args:
        target_names: Names of the output pseudobulks. Used to derive ``n_tasks``
            when ``n_tasks`` is not provided explicitly.
        n_tasks: Number of output tasks. If None, derived from ``len(target_names)``.
        mask: Whether to use a gene mask input channel.
        input_length: Input sequence length in base pairs.
        pretrained_enformer: Optional HuggingFace repo ID (e.g.
            ``"EleutherAI/enformer-official-rough"``) to initialise the trunk
            from pretrained weights.  The head and gene-mask channel remain
            randomly initialised.  If None, trains from random initialisation.

    Returns:
        EnformerDecimaWrapper instance.

    Raises:
        ValueError: If neither ``target_names`` nor ``n_tasks`` is provided.
    """
    if n_tasks is None:
        if target_names is None:
            msg = "Either 'n_tasks' or 'target_names' must be provided to create_enformer_decima."
            logger.error(msg)
            raise ValueError(msg)
        n_tasks = len(target_names)

    wrapper = EnformerDecimaWrapper(
        n_tasks=n_tasks,
        mask=mask,
        input_length=input_length,
        target_names=target_names,
    )

    if pretrained_enformer is not None:
        _load_enformer_trunk(wrapper, pretrained_enformer)

    return wrapper


def create_alphagenome_decima(
    target_names: list[str] | None,
    n_tasks: int | None = None,
    mask: bool = True,
    input_length: int = ALPHAGENOME_DECIMA_DEFAULT_INPUT_LENGTH,
    organism_index: int = 0,
    gradient_checkpointing: bool = True,
    pretrained_alphagenome: str | None = None,
    **kwargs: object,
) -> "AlphaGenomeDecimaWrapper":
    """Create an :class:`AlphaGenomeDecimaWrapper` from Hydra config parameters.

    Args:
        target_names: Names of the output pseudobulks. Used to derive ``n_tasks``
            when ``n_tasks`` is not provided explicitly.
        n_tasks: Number of output tasks. If None, derived from ``len(target_names)``.
        mask: Whether to use a gene mask input channel.
        input_length: Input sequence length in base pairs.
        organism_index: AlphaGenome organism index (0 = human, 1 = mouse).
        gradient_checkpointing: Enable gradient checkpointing (strongly recommended
            for 1 Mbp inputs to avoid OOM).
        pretrained_alphagenome: Optional HuggingFace repo ID (e.g.
            ``"gtca/alphagenome_pytorch"``) to initialise the trunk from
            pretrained weights.  The head and gene-mask channel remain
            randomly initialised.  If None, trains from random initialisation.

    Returns:
        AlphaGenomeDecimaWrapper instance.

    Raises:
        ValueError: If neither ``target_names`` nor ``n_tasks`` is provided.
    """
    if n_tasks is None:
        if target_names is None:
            msg = "Either 'n_tasks' or 'target_names' must be provided to create_alphagenome_decima."
            logger.error(msg)
            raise ValueError(msg)
        n_tasks = len(target_names)

    wrapper = AlphaGenomeDecimaWrapper(
        n_tasks=n_tasks,
        mask=mask,
        input_length=input_length,
        organism_index=organism_index,
        target_names=target_names,
        gradient_checkpointing=gradient_checkpointing,
    )

    if pretrained_alphagenome is not None:
        _load_alphagenome_trunk(wrapper, pretrained_alphagenome)

    return wrapper


def _load_enformer_trunk(wrapper: "EnformerDecimaWrapper", source: str) -> None:
    """Load pretrained Enformer trunk weights into an EnformerDecimaWrapper in-place.

    Copies stem, conv_tower, transformer, crop_final, and final_pointwise weights
    from a pretrained Enformer checkpoint, skipping the output heads (different
    shape) and handling the 4→5 channel expansion for the gene mask input.

    Args:
        wrapper: EnformerDecimaWrapper to load weights into.
        source: HuggingFace repo ID (e.g. ``"EleutherAI/enformer-official-rough"``)
            or local path to a checkpoint file.
    """
    from enhancerdesigner.models.enformer import EnformerWrapper

    logger.info("Loading pretrained Enformer trunk from: %s", source)
    enformer = EnformerWrapper.from_pretrained(source)
    pretrained_sd = enformer.model.state_dict()  # keys like "stem.0.weight"

    wrapper_sd = wrapper.model.state_dict()  # same key space
    update: dict[str, torch.Tensor] = {}
    loaded, skipped = 0, 0

    for k, v in pretrained_sd.items():
        if "_heads" in k:
            skipped += 1
            continue
        if k not in wrapper_sd:
            skipped += 1
            continue
        wrapper_shape = wrapper_sd[k].shape
        if v.shape == wrapper_shape:
            update[k] = v
            loaded += 1
        elif wrapper_shape[1] == v.shape[1] + 1:
            # 4→5 channel expansion: keep random init for mask channel (index 4)
            update[k] = torch.cat([v, wrapper_sd[k][:, [-1], :]], dim=1)
            loaded += 1
        else:
            logger.debug("Skipping '%s': shape mismatch %s vs %s", k, v.shape, wrapper_shape)
            skipped += 1

    wrapper.model.load_state_dict(update, strict=False)
    logger.info(
        "Loaded %d Enformer trunk weights into EnformerDecimaWrapper (skipped %d)",
        loaded,
        skipped,
    )


def _load_alphagenome_trunk(wrapper: "AlphaGenomeDecimaWrapper", source: str) -> None:
    """Load pretrained AlphaGenome trunk weights into an AlphaGenomeDecimaWrapper in-place.

    Copies encoder, organism_embed, tower, and decoder weights from a pretrained
    AlphaGenome checkpoint, skipping the output heads (different shape) and
    handling the 4→5 channel expansion for the gene mask input.

    Args:
        wrapper: AlphaGenomeDecimaWrapper to load weights into.
        source: HuggingFace repo ID (e.g. ``"gtca/alphagenome_pytorch"``)
            or local path to a safetensors/checkpoint file.
    """
    from enhancerdesigner.models.alphagenome import AlphaGenomeWrapper

    logger.info("Loading pretrained AlphaGenome trunk from: %s", source)
    alphagenome = AlphaGenomeWrapper.from_pretrained(repo_id=source)
    pretrained_sd = alphagenome.model.state_dict()

    wrapper_sd = wrapper.model.state_dict()
    update: dict[str, torch.Tensor] = {}
    loaded, skipped = 0, 0

    # Keys to skip: output heads and non-trunk modules
    _skip_prefixes = (
        "heads.",
        "embedder_128bp.",
        "embedder_1bp.",
        "embedder_pair.",
        "contact_maps_head.",
        "splice_sites_",
    )

    for k, v in pretrained_sd.items():
        if any(k.startswith(p) for p in _skip_prefixes):
            skipped += 1
            continue
        if k not in wrapper_sd:
            skipped += 1
            continue
        wrapper_shape = wrapper_sd[k].shape
        if v.shape == wrapper_shape:
            update[k] = v
            loaded += 1
        elif wrapper_shape[1] == v.shape[1] + 1:
            # 4→5 channel expansion for gene mask
            update[k] = torch.cat([v, wrapper_sd[k][:, [-1], :]], dim=1)
            loaded += 1
        else:
            logger.debug("Skipping '%s': shape mismatch %s vs %s", k, v.shape, wrapper_shape)
            skipped += 1

    wrapper.model.load_state_dict(update, strict=False)
    logger.info(
        "Loaded %d AlphaGenome trunk weights into AlphaGenomeDecimaWrapper (skipped %d)",
        loaded,
        skipped,
    )
