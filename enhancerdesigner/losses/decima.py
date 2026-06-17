"""Decima task-wise Poisson + Multinomial loss.

Adapted from the original Genentech implementation.  The loss operates across
the pseudobulk axis for a single gene rather than within a single sample:

* **Multinomial term** — compares the predicted distribution of expression across
  pseudobulks with the true distribution (profile shape across cell types).
* **Poisson term** — applied to the summed expression across all pseudobulks,
  weighted by ``total_weight`` to de-emphasise absolute magnitude.

References:
    Decima paper: https://www.biorxiv.org/content/10.1101/2024.10.09.617507v3
    Original Borzoi loss decomposition: https://doi.org/10.1038/s41588-024-02053-6
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from enhancerdesigner.utils.logger import setup_logger

__all__ = ["DecimaLoss"]

logger = setup_logger(__name__)


class DecimaLoss(nn.Module):
    """Task-wise Poisson + Multinomial loss for Decima gene expression prediction.

    Inputs are expected in the project's standard output convention
    ``(B, output_bins, n_tasks)`` where ``output_bins == 1`` for Decima
    (global average pool).  The singleton ``output_bins`` dimension is
    squeezed before computing the loss.

    The loss decomposes into:

    * ``multinomial_term``: ``−sum(target * log(input / sum(input)))`` averaged
      across the batch, measuring how well the model captures the *relative*
      expression profile across pseudobulks.
    * ``poisson_term``: ``PoissonNLL(sum(input), sum(target))`` on the *total*
      expression, weighted by ``total_weight`` (default 10⁻⁴ to
      de-emphasise absolute magnitude as in the paper).

    Args:
        total_weight: Weight applied to the Poisson term.  The paper uses 10⁻⁴
            so the model focuses on predicting expression profiles rather than
            absolute magnitudes.
        eps: Unused; kept for API compatibility.
    """

    def __init__(self, total_weight: float = 1e-4, eps: float = 1e-7) -> None:
        super().__init__()
        self.total_weight = total_weight
        self.eps = eps

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        """Compute Decima loss.

        Args:
            input: Model predictions of shape ``(B, 1, n_tasks)`` in log-space
                (Decima head outputs log(CPM+1)).  The ``output_bins=1`` dimension
                is squeezed internally.
            target: Ground-truth log(CPM+1) values of shape ``(B, 1, n_tasks)``
                or ``(B, n_tasks)``.

        Returns:
            Scalar loss value.
        """
        # Squeeze the output_bins=1 dim → (B, n_tasks)
        input = input.squeeze(1)
        target = target.squeeze(1) if target.dim() == 3 else target

        # The model outputs log(CPM+1); exponentiate to get CPM space for the loss
        input_exp = torch.exp(input)  # (B, n_tasks)

        total_target = target.sum(dim=-1)  # (B,)
        total_input = input_exp.sum(dim=-1)  # (B,)

        # Poisson term on summed expression, averaged across batch
        poisson_term = self.total_weight * F.poisson_nll_loss(
            total_input, total_target, log_input=False, reduction="mean"
        )

        # Multinomial term: −target * log(p_input), averaged across batch × tasks
        p_input = input_exp / total_input.unsqueeze(1).clamp(min=self.eps)  # (B, n_tasks)
        multinomial_term = -(target * torch.log(p_input.clamp(min=self.eps))).mean()

        loss = multinomial_term + poisson_term

        logger.debug(
            "DecimaLoss: multinomial=%.6f poisson=%.6f total=%.6f",
            multinomial_term.item(),
            poisson_term.item(),
            loss.item(),
        )

        return loss
