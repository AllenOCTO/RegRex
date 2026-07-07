"""
Model for finetuning on MPRA data using the convolutional
tower from a pre-trained seq2fun model that uses long sequences as input
and predicts multiple tracks as output (for example, Enformer, Borzoi, or Alphagenome).
"""

from typing import cast

import torch
import torch.nn as nn

from regrex.models.base import BaseModel
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import indices_to_onehot

logger = setup_logger(__name__)


class MPRABaseModel(BaseModel):
    """
    Concrete MPRA model that attaches a linear head to a frozen or trainable
    feature extractor from a pre-trained seq2fun model (e.g. Enformer, Borzoi).

    The feature extractor must expose an ``output_dim`` attribute giving the
    size of the pooled embedding it returns (shape ``(B, output_dim)``).

    Output shape follows the project convention: ``(B, 1, num_outputs)``,
    i.e. ``output_bins=1`` and ``bin_size=1`` (scalar prediction per sequence).

    Parameters
    ----------
    feature_extractor:
        A :class:`torch.nn.Module` that maps ``(B, L, 4)`` one-hot input to
        a pooled feature vector of shape ``(B, output_dim)``.  Must expose
        ``output_dim: int``.
    num_outputs:
        Number of MPRA output tracks (e.g. number of cell types).
    target_names:
        Names of the output tracks, length must equal ``num_outputs``.
    input_length:
        Expected input sequence length in base pairs.
    freeze_backbone:
        When ``True``, freeze the feature extractor (``requires_grad=False`` on all
        its parameters) and keep it in eval mode, so only the linear head is trained.
        This is the "probing" setup. When ``False`` (default) the whole model is
        fine-tuned end-to-end.
    """

    def __init__(
        self,
        feature_extractor: nn.Module,
        num_outputs: int,
        target_names: list[str],
        input_length: int,
        freeze_backbone: bool = False,
        hidden_sizes: list[int] | None = None,
        dropout: float = 0.0,
        activation: str = "relu",
    ) -> None:
        super().__init__()

        if len(target_names) != num_outputs:
            raise ValueError(f"len(target_names)={len(target_names)} must equal num_outputs={num_outputs}")

        self.feature_extractor = feature_extractor
        self.num_outputs = num_outputs
        self._target_names = target_names
        self._input_length = input_length
        self.freeze_backbone = freeze_backbone
        self.mpra_head = self._build_head(
            cast(int, feature_extractor.output_dim), hidden_sizes or [], dropout, activation, num_outputs
        )

        if freeze_backbone:
            self._set_backbone_trainable(False)
            logger.info("freeze_backbone=True: feature extractor frozen; training the head only (probing).")

    @staticmethod
    def _build_head(
        in_dim: int, hidden_sizes: list[int], dropout: float, activation: str, num_outputs: int
    ) -> nn.Module:
        """Build the prediction head: [Linear -> Dropout -> act]* -> Linear(num_outputs).

        Empty ``hidden_sizes`` yields a single linear layer (backward compatible).
        """
        acts = {"relu": nn.ReLU, "gelu": nn.GELU}
        if activation not in acts:
            raise ValueError(f"activation must be one of {list(acts)}, got {activation!r}")
        if not hidden_sizes:
            return nn.Linear(in_dim, num_outputs)  # single linear (back-compat)
        layers: list[nn.Module] = []
        prev = in_dim
        for hidden in hidden_sizes:
            layers += [nn.Linear(prev, hidden), nn.Dropout(dropout), acts[activation]()]
            prev = hidden
        layers.append(nn.Linear(prev, num_outputs))
        return nn.Sequential(*layers)

    def _set_backbone_trainable(self, trainable: bool) -> None:
        """Toggle encoder grad + eval/train mode (shared by freeze/unfreeze)."""
        for param in self.feature_extractor.parameters():
            param.requires_grad_(trainable)
        self.feature_extractor.train(trainable and self.training)

    def unfreeze_backbone(self) -> None:
        """Unfreeze the encoder for end-to-end fine-tuning (Stage 2 of two-stage training)."""
        self.freeze_backbone = False
        self._set_backbone_trainable(True)
        logger.info("Unfroze feature extractor: fine-tuning encoder + head end-to-end.")

    # ------------------------------------------------------------------
    # Forward paths
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Training path. Converts integer-encoded input to one-hot and runs
        the model.

        Parameters
        ----------
        x:
            Integer-encoded sequence of shape ``(B, L)``.

        Returns
        -------
        Predictions of shape ``(B, 1, num_outputs)``.
        """
        return self.forward_onehot(indices_to_onehot(x))

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        """
        Differentiable path for gradient-based sequence design.

        Parameters
        ----------
        x:
            One-hot encoded sequence, channels-last: ``(B, L, 4)``.
        species:
            Unused; accepted for interface compatibility.

        Returns
        -------
        Predictions of shape ``(B, 1, num_outputs)``.
        """
        features = self.feature_extractor(x)  # (B, output_dim)
        out = self.mpra_head(features)  # (B, num_outputs)
        return out.unsqueeze(1)  # (B, 1, num_outputs)

    def train(self, mode: bool = True) -> "MPRABaseModel":
        """Set training mode, keeping a frozen feature extractor in eval mode.

        Lightning calls ``.train()`` at the start of each epoch, which would otherwise
        re-enable BatchNorm/dropout updates in a frozen backbone. When
        ``freeze_backbone`` is set we force the extractor back to eval so the probe
        sees a fixed backbone.
        """
        super().train(mode)
        if self.freeze_backbone:
            self.feature_extractor.eval()
        return self

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def target_names(self) -> list[str]:
        """Names of the MPRA output tracks."""
        return self._target_names

    @property
    def input_length(self) -> int:
        """Expected input sequence length in base pairs."""
        return self._input_length

    @property
    def bin_size(self) -> int:
        """Always 1 — MPRA models produce a single scalar per sequence."""
        return 1

    @property
    def output_bins(self) -> int:
        """Always 1 — MPRA models produce a single scalar per sequence."""
        return 1


def create_mpra_model(
    feature_extractor_name: str,
    target_names: list[str],
    input_length: int,
    freeze_backbone: bool = False,
    hidden_sizes: list[int] | None = None,
    dropout: float = 0.0,
    activation: str = "relu",
    **kwargs,
) -> "MPRABaseModel":
    """
    Factory function for :class:`MPRABaseModel`.

    Intended to be used as the ``_target_`` value in Hydra model configs so
    that ``target_names`` can be injected at runtime from the data module.

    Parameters
    ----------
    feature_extractor_name:
        Name of the pretrained feature extractor to load.  Passed to
        :func:`~regrex.mpra.feature_extractors.get_feature_extractor`.
        Supported values: ``"enformer"``, ``"borzoi"``, ``"alphagenome"``.
    target_names:
        Names of the MPRA output tracks.
    input_length:
        Expected input sequence length in base pairs.
    freeze_backbone:
        When ``True``, freeze the feature extractor and train only the head
        (probing). Defaults to ``False`` (full fine-tuning).
    hidden_sizes:
        Hidden layer widths for the MLP head. Empty/``None`` = single linear layer.
    dropout:
        Dropout applied after each hidden layer.
    activation:
        Hidden-layer activation, ``"relu"`` or ``"gelu"``.
    **kwargs:
        Additional keyword arguments forwarded to ``get_feature_extractor``
        (e.g. ``pooling``, ``n_bins`` for the AlphaGenome backbone).

    Returns
    -------
    MPRABaseModel
        Ready-to-train model with a randomly initialised linear head and a
        (optionally frozen) pretrained convolutional feature extractor.

    Examples
    --------
    >>> model = create_mpra_model(
    ...     feature_extractor_name="enformer",
    ...     target_names=["K562", "HepG2"],
    ...     input_length=200,
    ... )
    >>> model.num_outputs
    2
    """
    # Import here to avoid circular imports at module load time
    from regrex.mpra.feature_extractors import get_feature_extractor

    extractor = get_feature_extractor(feature_extractor_name, **kwargs)
    return MPRABaseModel(
        feature_extractor=extractor,
        num_outputs=len(target_names),
        target_names=list(target_names),
        input_length=input_length,
        freeze_backbone=freeze_backbone,
        hidden_sizes=hidden_sizes,
        dropout=dropout,
        activation=activation,
    )
