"""
Integration test: training an MPRA model end-to-end with simulated data.

Covers the full training loop:
  - Build an MPRABaseModel with a stub Enformer-style feature extractor
  - Wrap it in a minimal PyTorch Lightning module
  - Generate variable-length (200–300 bp) integer-encoded sequences whose
    scalar targets for each of 3 output tracks are driven by the count of a
    short motif in the sequence plus Gaussian noise
  - Run training for multiple epochs via Trainer
  - Assert that training completes without error, output shapes are correct,
    and that loss decreases over training
"""

import pytest
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader, Dataset, TensorDataset

import lightning as L
from lightning import Trainer
import matplotlib
matplotlib.use("Agg")  # non-interactive backend, safe in test environments
import matplotlib.pyplot as plt

from enhancerdesigner.mpra.mpra_model import MPRABaseModel


# ---------------------------------------------------------------------------
# Simulated-data constants
# ---------------------------------------------------------------------------
BATCH_SIZE = 4
SEQ_LEN_MIN = 200   # variable-length sequences: minimum bp
SEQ_LEN_MAX = 300   # variable-length sequences: maximum bp
NUM_OUTPUTS = 3
OUTPUT_DIM = 16
N_TRAIN = 24
N_VAL = 8
TARGET_NAMES = ["brain", "liver", "heart"]
LEARNING_RATE = 1e-3
NOISE_STD = 0.2
MOTIF_WEIGHT = 3.0

# One short motif per output track (A=0, C=1, G=2, T=3)
# brain: ACAT, liver: TGCA, heart: GCGC
_MOTIFS: list[list[int]] = [
    [0, 1, 0, 3],   # ACAT
    [3, 2, 1, 0],   # TGCA
    [2, 1, 2, 1],   # GCGC
]


# ---------------------------------------------------------------------------
# Motif-based data simulation
# ---------------------------------------------------------------------------

def _count_motif(seq: torch.Tensor, motif: list[int]) -> int:
    """Count non-overlapping occurrences of ``motif`` in a 1-D integer-encoded sequence."""
    m = len(motif)
    motif_t = torch.tensor(motif, dtype=seq.dtype)
    count = 0
    i = 0
    while i <= len(seq) - m:
        if torch.equal(seq[i : i + m], motif_t):
            count += 1
            i += m  # skip past this match (non-overlapping)
        else:
            i += 1
    return count


def _motif_targets(seq: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """
    Build a ``(1, NUM_OUTPUTS)`` target tensor for one sequence.

    For track k: target = MOTIF_WEIGHT * count(motif_k, seq) + N(0, NOISE_STD)
    """
    values = [
        MOTIF_WEIGHT * _count_motif(seq, motif)
        + torch.randn(1, generator=rng).item() * NOISE_STD
        for motif in _MOTIFS
    ]
    return torch.tensor(values, dtype=torch.float32).unsqueeze(0)  # (1, NUM_OUTPUTS)


class _MotifDataset(Dataset):
    """
    Generates ``n`` variable-length sequences (lengths uniformly sampled from
    [SEQ_LEN_MIN, SEQ_LEN_MAX]) and matching motif-derived scalar targets.

    Sequences are stored unpadded; padding to max-length in a batch is handled
    by the collate function.
    """

    def __init__(self, n: int, seed: int = 42):
        rng = torch.Generator().manual_seed(seed)
        lengths = torch.randint(SEQ_LEN_MIN, SEQ_LEN_MAX + 1, (n,), generator=rng)
        self.seqs: list[torch.Tensor] = []
        self.targets: list[torch.Tensor] = []
        for length in lengths.tolist():
            seq = torch.randint(0, 4, (length,), generator=rng)
            self.seqs.append(seq)
            self.targets.append(_motif_targets(seq, rng))

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int):
        return self.seqs[idx], self.targets[idx]


def _collate_variable_length(batch):
    """
    Collate variable-length sequences into a padded batch.

    Padding value is ``-1`` (the project convention for padding in
    integer-encoded sequences; ``indices_to_onehot`` maps it to ONEHOT_PAD).
    """
    seqs, targets = zip(*batch)
    max_len = max(s.size(0) for s in seqs)
    padded = torch.full((len(seqs), max_len), -1, dtype=torch.long)
    for i, s in enumerate(seqs):
        padded[i, : s.size(0)] = s
    return padded, torch.stack(targets)  # (B, max_len), (B, 1, NUM_OUTPUTS)


# ---------------------------------------------------------------------------
# Stub feature extractor (mimics the Enformer conv-tower interface)
# ---------------------------------------------------------------------------

class _StubEnformerExtractor(nn.Module):
    """
    Lightweight stand-in for the Enformer convolutional tower.

    Maps (B, L, 4) → (B, output_dim) exactly as the real extractor does.
    Uses a single Conv1d + adaptive pool so it exercises the same channel
    contracting pathway without requiring any pretrained weights.
    """

    def __init__(self, output_dim: int = OUTPUT_DIM):
        super().__init__()
        self.output_dim = output_dim
        self.conv = nn.Conv1d(4, output_dim, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, 4) → (B, 4, L) → conv → pool → (B, output_dim)
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        x = self.pool(x).squeeze(-1)
        return x


# ---------------------------------------------------------------------------
# Minimal Lightning wrapper for MPRABaseModel
# ---------------------------------------------------------------------------

class _MPRALightningModule(L.LightningModule):
    """Minimal Lightning wrapper used only inside this integration test."""

    def __init__(self, model: MPRABaseModel, lr: float = LEARNING_RATE):
        super().__init__()
        self.model = model
        self.lr = lr
        self.loss_fn = nn.MSELoss()
        self.train_losses: list[float] = []

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        seqs, targets = batch          # seqs: (B, L), targets: (B, 1, C)
        preds = self.model(seqs)       # (B, 1, C)
        loss = self.loss_fn(preds, targets)
        self.log("train_loss", loss, on_epoch=True, on_step=False, prog_bar=False)
        return loss

    def validation_step(self, batch, batch_idx):
        seqs, targets = batch
        preds = self.model(seqs)
        loss = self.loss_fn(preds, targets)
        self.log("val_loss", loss, prog_bar=False)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)


_PLOTS_DIR = Path(__file__).parent / "plots"


# ---------------------------------------------------------------------------
# Loss recorder callback
# ---------------------------------------------------------------------------

class _LossRecorder(L.Callback):
    """Accumulates per-epoch train and validation losses during a training run."""

    def __init__(self):
        self.train_losses: list[float] = []
        self.val_losses: list[float] = []

    def on_train_epoch_end(self, trainer: Trainer, pl_module: L.LightningModule) -> None:
        if "train_loss" in trainer.callback_metrics:
            self.train_losses.append(trainer.callback_metrics["train_loss"].item())

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: L.LightningModule) -> None:
        if "val_loss" in trainer.callback_metrics:
            self.val_losses.append(trainer.callback_metrics["val_loss"].item())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_dataloaders():
    """
    Return (train_loader, val_loader) with variable-length integer-encoded
    sequences (200–300 bp) and motif-driven scalar targets.
    """
    train_loader = DataLoader(
        _MotifDataset(N_TRAIN, seed=42),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=_collate_variable_length,
    )
    val_loader = DataLoader(
        _MotifDataset(N_VAL, seed=99),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=_collate_variable_length,
    )
    return train_loader, val_loader


def _make_lightning_module() -> _MPRALightningModule:
    extractor = _StubEnformerExtractor(OUTPUT_DIM)
    model = MPRABaseModel(
        feature_extractor=extractor,
        num_outputs=NUM_OUTPUTS,
        target_names=TARGET_NAMES,
        input_length=SEQ_LEN_MAX,  # upper bound; actual lengths vary per sample
    )
    return _MPRALightningModule(model)


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------

class TestMPRATrainingIntegration:
    """End-to-end training loop with simulated data."""

    @pytest.fixture
    def dataloaders(self):
        return _make_dataloaders()

    def test_training_completes_without_error(self, dataloaders, tmp_path):
        """Full training loop runs to completion."""
        train_loader, val_loader = dataloaders
        trainer = Trainer(
            max_epochs=2,
            accelerator="cpu",
            enable_progress_bar=False,
            enable_model_summary=False,
            logger=False,
            default_root_dir=str(tmp_path),
        )
        trainer.fit(_make_lightning_module(), train_loader, val_loader)

    def test_output_shape_contract(self):
        """forward() produces (B, 1, num_outputs) for variable-length padded input."""
        lm = _make_lightning_module()
        # Simulate a padded batch: different real lengths, rest is -1 (PAD)
        x = torch.full((BATCH_SIZE, SEQ_LEN_MAX), -1, dtype=torch.long)
        for i, length in enumerate(range(SEQ_LEN_MIN, SEQ_LEN_MIN + BATCH_SIZE)):
            x[i, :length] = torch.randint(0, 4, (length,))
        out = lm(x)
        assert out.shape == (BATCH_SIZE, 1, NUM_OUTPUTS)

    def test_loss_decreases_over_training(self, dataloaders, tmp_path):
        """Train loss after 5 epochs should be lower than after 1 epoch."""
        train_loader, val_loader = dataloaders

        def _run(max_epochs):
            lm = _make_lightning_module()
            trainer = Trainer(
                max_epochs=max_epochs,
                accelerator="cpu",
                enable_progress_bar=False,
                enable_model_summary=False,
                logger=False,
                default_root_dir=str(tmp_path),
            )
            trainer.fit(lm, train_loader, val_loader)
            return trainer.callback_metrics.get("train_loss", None)

        loss_1 = _run(1)
        loss_5 = _run(5)
        assert loss_1 is not None and loss_5 is not None
        assert loss_5 < loss_1, (
            f"Expected loss to decrease: loss@1={loss_1:.4f}, loss@5={loss_5:.4f}"
        )

    def test_loss_curve_and_scatter_plot(self, dataloaders, tmp_path):
        """
        Train to convergence (early stopping on val_loss) and save two diagnostic
        plots to tests/integration/plots/:
          - loss_curve.png  : train and val MSE loss per epoch
          - pred_vs_actual.png : predicted vs actual values on the val set
            (one panel per output track)
        """
        from lightning.pytorch.callbacks import EarlyStopping

        train_loader, val_loader = dataloaders
        lm = _make_lightning_module()
        recorder = _LossRecorder()
        early_stop = EarlyStopping(
            monitor="val_loss",
            patience=10,
            min_delta=1e-4,
            mode="min",
            verbose=False,
        )

        trainer = Trainer(
            max_epochs=500,          # high ceiling; early stopping will fire first
            accelerator="cpu",
            enable_progress_bar=False,
            enable_model_summary=False,
            logger=False,
            callbacks=[recorder, early_stop],
            default_root_dir=str(tmp_path),
        )
        trainer.fit(lm, train_loader, val_loader)
        print(f"\nStopped at epoch {trainer.current_epoch}")

        _PLOTS_DIR.mkdir(parents=True, exist_ok=True)

        # ---- loss curve ----
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(recorder.train_losses, label="train")
        if recorder.val_losses:
            ax.plot(recorder.val_losses, label="val")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE loss")
        ax.set_title("MPRA training loss curve")
        ax.legend()
        loss_curve_path = _PLOTS_DIR / "loss_curve.png"
        fig.savefig(loss_curve_path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        print(f"\nLoss curve saved to: {loss_curve_path}")

        # ---- scatter: predicted vs actual (val set) ----
        lm.model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for seqs, targets in val_loader:
                preds = lm.model(seqs)          # (B, 1, NUM_OUTPUTS)
                all_preds.append(preds.squeeze(1))   # (B, NUM_OUTPUTS)
                all_targets.append(targets.squeeze(1))  # (B, NUM_OUTPUTS)
        preds_np = torch.cat(all_preds).numpy()    # (N, NUM_OUTPUTS)
        targets_np = torch.cat(all_targets).numpy()

        fig, axes = plt.subplots(1, NUM_OUTPUTS, figsize=(4 * NUM_OUTPUTS, 4))
        for k, (ax, name) in enumerate(zip(axes, TARGET_NAMES)):
            ax.scatter(targets_np[:, k], preds_np[:, k], alpha=0.7, edgecolors="k", linewidths=0.5)
            lims = [
                min(targets_np[:, k].min(), preds_np[:, k].min()),
                max(targets_np[:, k].max(), preds_np[:, k].max()),
            ]
            ax.plot(lims, lims, "r--", linewidth=1, label="y=x")
            ax.set_xlabel("Actual")
            ax.set_ylabel("Predicted")
            ax.set_title(name)
        fig.suptitle("Predicted vs Actual (val set)")
        scatter_path = _PLOTS_DIR / "pred_vs_actual.png"
        fig.savefig(scatter_path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        print(f"Scatter plot saved to: {scatter_path}")

        assert loss_curve_path.exists()
        assert scatter_path.exists()


# ---------------------------------------------------------------------------
# Integration tests using the REAL Enformer feature extractor
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.integration
class TestMPRAWithRealEnformerExtractor:
    """
    End-to-end tests that call get_feature_extractor("enformer") without any
    mocking, so the actual Enformer convolutional tower (pretrained weights) is
    used as the feature extractor.

    These tests are marked ``slow`` because they require loading the Enformer
    checkpoint. Run with ``pytest -m slow`` or include explicitly by path.
    """

    # Enformer conv-tower output size is fixed at 1536 channels.
    _OUTPUT_DIM = 1536
    # Use the Enformer-required sequence length (or a shorter multiple if testing
    # proves too slow; 196608 is the canonical value).
    _SEQ_LEN = 196608

    @pytest.fixture(scope="class")
    def extractor(self):
        """Load the real Enformer feature extractor once per class."""
        from enhancerdesigner.mpra.feature_extractors import get_feature_extractor
        return get_feature_extractor("enformer")

    @pytest.fixture(scope="class")
    def mpra_model(self, extractor):
        return MPRABaseModel(
            feature_extractor=extractor,
            num_outputs=NUM_OUTPUTS,
            target_names=TARGET_NAMES,
            input_length=self._SEQ_LEN,
        )

    def test_extractor_output_dim(self, extractor):
        """Real extractor must expose output_dim == 1536."""
        assert extractor.output_dim == self._OUTPUT_DIM

    def test_forward_output_shape(self, mpra_model):
        """MPRABaseModel with real extractor returns correct output shape."""
        x = torch.randint(0, 4, (2, self._SEQ_LEN))
        with torch.no_grad():
            out = mpra_model(x)
        assert out.shape == (2, 1, NUM_OUTPUTS)

    def test_training_step(self, mpra_model, tmp_path):
        """One epoch of training completes without error."""
        rng = torch.Generator().manual_seed(0)
        seqs = torch.randint(0, 4, (4, self._SEQ_LEN), generator=rng)
        targets = torch.randn(4, 1, NUM_OUTPUTS, generator=rng)

        lm = _MPRALightningModule(mpra_model, lr=LEARNING_RATE)
        loader = DataLoader(TensorDataset(seqs, targets), batch_size=2)
        trainer = Trainer(
            max_epochs=1,
            accelerator="cpu",
            enable_progress_bar=False,
            enable_model_summary=False,
            logger=False,
            default_root_dir=str(tmp_path),
        )
        trainer.fit(lm, loader)


@pytest.mark.slow
@pytest.mark.integration
class TestMPRAWithRealBorzoiExtractor:
    """
    End-to-end tests that call get_feature_extractor("borzoi") without any
    mocking, so the actual Borzoi convolutional tower (pretrained weights) is
    used as the feature extractor.

    Marked ``slow`` because they require loading the Borzoi checkpoint.
    Run with ``pytest -m slow`` or include explicitly by path.
    """

    # Borzoi output_dim matches config.dim of the default checkpoint.
    _OUTPUT_DIM = 1536
    # Borzoi canonical input length.
    _SEQ_LEN = 524288

    @pytest.fixture(scope="class")
    def extractor(self):
        """Load the real Borzoi feature extractor once per class."""
        from enhancerdesigner.mpra.feature_extractors import get_feature_extractor
        return get_feature_extractor("borzoi")

    @pytest.fixture(scope="class")
    def mpra_model(self, extractor):
        return MPRABaseModel(
            feature_extractor=extractor,
            num_outputs=NUM_OUTPUTS,
            target_names=TARGET_NAMES,
            input_length=self._SEQ_LEN,
        )

    def test_extractor_output_dim(self, extractor):
        """Real Borzoi extractor must expose output_dim == 1536 (config.dim for johahi/borzoi-replicate-0)."""
        assert extractor.output_dim == self._OUTPUT_DIM

    def test_forward_output_shape(self, mpra_model):
        """MPRABaseModel with real Borzoi extractor returns correct output shape."""
        x = torch.randint(0, 4, (2, self._SEQ_LEN))
        with torch.no_grad():
            out = mpra_model(x)
        assert out.shape == (2, 1, NUM_OUTPUTS)

    def test_training_step(self, mpra_model, tmp_path):
        """One epoch of training completes without error."""
        rng = torch.Generator().manual_seed(0)
        seqs = torch.randint(0, 4, (4, self._SEQ_LEN), generator=rng)
        targets = torch.randn(4, 1, NUM_OUTPUTS, generator=rng)

        lm = _MPRALightningModule(mpra_model, lr=LEARNING_RATE)
        loader = DataLoader(TensorDataset(seqs, targets), batch_size=2)
        trainer = Trainer(
            max_epochs=1,
            accelerator="cpu",
            enable_progress_bar=False,
            enable_model_summary=False,
            logger=False,
            default_root_dir=str(tmp_path),
        )
        trainer.fit(lm, loader)
