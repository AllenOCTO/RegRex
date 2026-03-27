"""
Model for finetuning on MPRA data using the convolutional
tower from a pre-trained seq2fun model that uses long sequences as input
and predicts multiple tracks as output (for example, Enformer, Borzoi, or Alphagenome).
"""

import torch
import torch.nn as nn

from enhancerdesigner.models.base import BaseModel
from enhancerdesigner.utils.logger import setup_logger
from enhancerdesigner.utils.sequence_encoding import indices_to_onehot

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
    """

    def __init__(
        self,
        feature_extractor: nn.Module,
        num_outputs: int,
        target_names: list[str],
        input_length: int,
    ) -> None:
        super().__init__()

        if len(target_names) != num_outputs:
            raise ValueError(
                f"len(target_names)={len(target_names)} must equal num_outputs={num_outputs}"
            )

        self.feature_extractor = feature_extractor
        self.num_outputs = num_outputs
        self._target_names = target_names
        self._input_length = input_length
        self.mpra_head = nn.Linear(feature_extractor.output_dim, num_outputs)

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
        features = self.feature_extractor(x)          # (B, output_dim)
        out = self.mpra_head(features)                 # (B, num_outputs)
        return out.unsqueeze(1)                        # (B, 1, num_outputs)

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
        :func:`~enhancerdesigner.mpra.feature_extractors.get_feature_extractor`.
        Supported values: ``"enformer"``, ``"borzoi"``.
    target_names:
        Names of the MPRA output tracks.
    input_length:
        Expected input sequence length in base pairs.
    **kwargs:
        Additional keyword arguments forwarded to ``get_feature_extractor``.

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
    from enhancerdesigner.mpra.feature_extractors import get_feature_extractor

    extractor = get_feature_extractor(feature_extractor_name, **kwargs)
    return MPRABaseModel(
        feature_extractor=extractor,
        num_outputs=len(target_names),
        target_names=list(target_names),
        input_length=input_length,
    )
