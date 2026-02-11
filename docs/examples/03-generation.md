# Example 3: Generating Optimized Sequences with LEDIDI

**Time to complete**: 15 minutes

Learn how to use LEDIDI (Likelihood-free Evolutionary Design with Informative Priors) to generate DNA sequences optimized for high enhancer activity.

## What You'll Learn

- Set up LEDIDI sequence generation
- Configure optimization parameters
- Use different sequence providers (random, file, genomic)
- Analyze optimization results
- Compare before/after sequences

## Prerequisites

- Enhancer Designer installed (see [Installation](../getting-started/installation.md))
- GPU recommended (faster optimization)
- 8GB+ RAM
- Oracle model (pretrained or your trained model)

---

## Quick Start: 5-Minute Generation

The fastest way to generate sequences:

```bash
# Generate using command-line interface
uv run python enhancerdesigner/generate.py \
    generator=ledidi \
    generator.target_improvement=2.0 \
    generator.ledidi_params.max_iter=50 \
    name=quick_generation
```

This command:

- Uses LEDIDI generator with default pretrained oracle
- Targets 2x improvement in predicted activity
- Runs for up to 50 iterations
- Saves results to `outputs/quick_generation/`

---

## Step 1: Simple Generation Script

Create `generate_example.py`:

```python
import torch
import numpy as np
from enhancerdesigner.generating.generator import LedidiGenerator
from enhancerdesigner.data.generate_inputs import RandomSequenceProvider
from enhancerdesigner.models.enformer import load_pretrained_enformer

def main():
    # Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Step 1: Load oracle model (pretrained Enformer)
    print("\nLoading oracle model...")
    oracle = load_pretrained_enformer(
        model_name="EleutherAI/enformer-official-rough",
        target_length=896,
    )
    oracle = oracle.to(device)
    oracle.eval()
    print("Oracle loaded!")

    # Step 2: Create sequence provider (random starting sequences)
    print("\nCreating sequence provider...")
    sequence_provider = RandomSequenceProvider(
        length=2048,          # Sequence length to optimize
        num_sequences=3,      # Number of sequences to generate
        random_state=42       # For reproducibility
    )
    print(f"Will generate {sequence_provider.num_sequences} sequences")

    # Step 3: Create LEDIDI generator
    print("\nSetting up LEDIDI generator...")
    generator = LedidiGenerator(
        model=oracle,
        sequence_provider=sequence_provider,
        target_improvement=2.0,  # Target 2x improvement
        ledidi_params={
            "max_iter": 100,            # Maximum iterations
            "early_stopping_iter": 20,  # Stop if no improvement for 20 iters
            "lr": 0.1,                  # Learning rate
            "l": 0.01,                  # Input loss weight (regularization)
            "batch_size": 3,            # Process all sequences together
            "verbose": True,            # Print progress
        }
    )

    # Step 4: Run optimization
    print("\nRunning LEDIDI optimization...")
    print("-" * 60)
    results = generator.generate()
    print("-" * 60)

    # Step 5: Analyze results
    print("\nOptimization complete!")
    print(f"Generated {len(results)} sequences")

    for i, result in enumerate(results, 1):
        print(f"\nSequence {i}:")
        print(f"  Initial activity: {result.get('initial_score', 'N/A')}")
        print(f"  Final activity: {result.get('final_score', 'N/A')}")
        if 'initial_score' in result and 'final_score' in result:
            improvement = result['final_score'] / result['initial_score']
            print(f"  Improvement: {improvement:.2f}x")
        print(f"  Sequence length: {len(result['sequence'])}")
        print(f"  Sequence preview: {result['sequence'][:50]}...")

    print("\nDone!")

if __name__ == "__main__":
    main()
```

Run it:

```bash
uv run python generate_example.py
```

**Expected output:**

```console
Using device: cuda
Loading oracle model...
Oracle loaded!
Creating sequence provider...
Will generate 3 sequences
Setting up LEDIDI generator...
Running LEDIDI optimization...
------------------------------------------------------------
Iteration 1/100: loss=5.234
Iteration 2/100: loss=4.987
...
Iteration 42/100: loss=2.156 (converged)
------------------------------------------------------------
Optimization complete!
Generated 3 sequences
...
```

---

## Step 2: Different Sequence Providers

### Random Sequences

```python
from enhancerdesigner.data.generate_inputs import RandomSequenceProvider

# Generate random starting sequences
provider = RandomSequenceProvider(
    length=2048,
    num_sequences=10,
    random_state=42  # For reproducibility
)
```

### From FASTA File

```python
from enhancerdesigner.data.generate_inputs import FileSequenceProvider

# Load sequences from FASTA file
provider = FileSequenceProvider(
    fasta_path="input_sequences.fa",
    target_length=2048,  # Pad/trim to this length
)
```

Create a sample FASTA file:

```bash
cat > input_sequences.fa << 'EOF'
>seq1
ATCGATCGATCGATCGATCGATCGATCGATCG
>seq2
GCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTA
EOF
```

### From Genomic Regions

```python
from enhancerdesigner.data.generate_inputs import GenomicRegionProvider

# Extract sequences from genomic coordinates
provider = GenomicRegionProvider(
    bed_file="regions.bed",     # BED file with regions
    fasta_file="hg38.fa",       # Reference genome
    target_length=2048,         # Center and extract this length
)
```

Create a sample BED file:

```bash
cat > regions.bed << 'EOF'
chr1 1000000 1002000
chr2 2000000 2002000
chr3 3000000 3002000
EOF
```

### Pre-defined Sequences

```python
from enhancerdesigner.data.generate_inputs import YamlSequenceProvider

# Use specific sequences
provider = YamlSequenceProvider(
    sequences=[
        "ATCG" * 512,  # 2048 bp
        "GCTA" * 512,  # 2048 bp
    ]
)
```

---

## Step 3: Optimize for Specific Tracks

Target specific cell types or genomic assays:

```python
import torch
from enhancerdesigner.generating.generator import LedidiGenerator
from enhancerdesigner.data.generate_inputs import RandomSequenceProvider
from enhancerdesigner.models.enformer import load_pretrained_enformer

# Load oracle
oracle = load_pretrained_enformer()
oracle.eval()

# Create custom scoring function for specific tracks
def custom_score_fn(predictions):
    """
    Score function that maximizes specific tracks.

    Args:
        predictions: [batch, 896, 5313] tensor

    Returns:
        scores: [batch] tensor (higher is better, will be negated for loss)
    """
    # Get center bin
    center_bin = 896 // 2
    center_preds = predictions[:, center_bin, :]  # [batch, 5313]

    # Example: Maximize tracks 0-10 (specific cell types)
    target_tracks = torch.arange(0, 10)
    track_activities = center_preds[:, target_tracks]  # [batch, 10]

    # Return mean activity across target tracks
    scores = track_activities.mean(dim=1)  # [batch]

    return scores

# Wrap oracle with custom scoring
class CustomOracle(torch.nn.Module):
    def __init__(self, base_model, score_fn):
        super().__init__()
        self.base_model = base_model
        self.score_fn = score_fn

    def forward(self, x):
        predictions = self.base_model(x)
        scores = self.score_fn(predictions)
        return scores

custom_oracle = CustomOracle(oracle, custom_score_fn)
custom_oracle.eval()

# Generate with custom oracle
generator = LedidiGenerator(
    model=custom_oracle,
    sequence_provider=RandomSequenceProvider(length=2048, num_sequences=5),
    target_improvement=3.0,
    ledidi_params={
        "max_iter": 150,
        "lr": 0.1,
        "l": 0.01,
    }
)

results = generator.generate()
```

---

## Step 4: Advanced Configuration

### Tune LEDIDI Parameters

```python
# Fine-grained control
generator = LedidiGenerator(
    model=oracle,
    sequence_provider=provider,
    target_improvement=4.0,     # Target 4x improvement
    ledidi_params={
        # Optimization
        "max_iter": 1000,           # Maximum iterations
        "early_stopping_iter": 100, # Early stopping patience
        "lr": 0.1,                  # Learning rate (0.01-0.5 typical)

        # Regularization
        "l": 0.01,                  # Input loss weight (0.001-0.1 typical)
                                     # Higher = more realistic sequences
                                     # Lower = more optimized sequences

        # Efficiency
        "batch_size": 4,            # Batch size
        "n_repeats": 1,             # Repeats per iteration
        "n_samples": 1,             # Samples per sequence

        # Logging
        "verbose": True,            # Print progress
        "return_history": True,     # Return optimization history
    }
)
```

### Parameter Impact

**Learning Rate (lr)**:

- Higher (0.5): Faster convergence, less stable
- Lower (0.01): Slower convergence, more stable
- Typical: 0.1

**Input Loss Weight (l)**:

- Higher (0.1): More realistic sequences, less optimized
- Lower (0.001): More optimized, potentially unrealistic
- Typical: 0.01

**Target Improvement**:

- 2.0: Modest improvement (more realistic)
- 4.0: Significant improvement
- 10.0: Aggressive optimization (may be unrealistic)

---

## Step 5: Analyze Optimization Progress

Track optimization over iterations:

```python
from enhancerdesigner.generating.generator import LedidiGenerator
import matplotlib.pyplot as plt

# Enable history tracking
generator = LedidiGenerator(
    model=oracle,
    sequence_provider=provider,
    target_improvement=2.0,
    ledidi_params={
        "max_iter": 100,
        "return_history": True,  # Enable this!
        "verbose": True,
    }
)

results = generator.generate()

# Plot optimization history
for i, result in enumerate(results, 1):
    if 'history' in result:
        history = result['history']

        plt.figure(figsize=(10, 6))

        # Plot total loss
        plt.subplot(2, 2, 1)
        plt.plot(history['total_loss'])
        plt.xlabel('Iteration')
        plt.ylabel('Total Loss')
        plt.title(f'Sequence {i}: Total Loss')

        # Plot output loss
        plt.subplot(2, 2, 2)
        plt.plot(history['output_loss'])
        plt.xlabel('Iteration')
        plt.ylabel('Output Loss')
        plt.title('Output Loss (Prediction)')

        # Plot input loss
        plt.subplot(2, 2, 3)
        plt.plot(history['input_loss'])
        plt.xlabel('Iteration')
        plt.ylabel('Input Loss')
        plt.title('Input Loss (Regularization)')

        # Plot predicted activity
        if 'scores' in history:
            plt.subplot(2, 2, 4)
            plt.plot(history['scores'])
            plt.xlabel('Iteration')
            plt.ylabel('Predicted Activity')
            plt.title('Predicted Activity')

        plt.tight_layout()
        plt.savefig(f'optimization_history_seq{i}.png')
        print(f"Saved optimization_history_seq{i}.png")
```

---

## Step 6: Compare Before and After

Analyze sequence changes:

```python
from enhancerdesigner.utils.sequence_encoding import one_hot_encode
import torch

def compare_sequences(initial_seq, optimized_seq, oracle, device):
    """Compare initial vs. optimized sequence."""

    # Encode sequences
    init_encoded = one_hot_encode(initial_seq, expand_dims=True).to(device)
    opt_encoded = one_hot_encode(optimized_seq, expand_dims=True).to(device)

    # Get predictions
    with torch.no_grad():
        init_pred = oracle(init_encoded)
        opt_pred = oracle(opt_encoded)

    # Extract center bin
    center_bin = 896 // 2
    init_center = init_pred[0, center_bin, :]
    opt_center = opt_pred[0, center_bin, :]

    # Calculate statistics
    print("\nSequence Comparison:")
    print("=" * 60)
    print(f"Length: {len(initial_seq)} bp")
    print(f"\nInitial sequence:")
    print(f"  Mean activity: {init_center.mean().item():.4f}")
    print(f"  Max activity: {init_center.max().item():.4f}")
    print(f"  Preview: {initial_seq[:50]}...")

    print(f"\nOptimized sequence:")
    print(f"  Mean activity: {opt_center.mean().item():.4f}")
    print(f"  Max activity: {opt_center.max().item():.4f}")
    print(f"  Preview: {optimized_seq[:50]}...")

    print(f"\nImprovement:")
    mean_improvement = opt_center.mean() / init_center.mean()
    max_improvement = opt_center.max() / init_center.max()
    print(f"  Mean: {mean_improvement.item():.2f}x")
    print(f"  Max: {max_improvement.item():.2f}x")

    # Sequence changes
    changes = sum(1 for a, b in zip(initial_seq, optimized_seq) if a != b)
    change_pct = (changes / len(initial_seq)) * 100
    print(f"\nSequence changes:")
    print(f"  {changes} bases changed ({change_pct:.1f}%)")

    # Nucleotide composition
    def count_bases(seq):
        return {base: seq.count(base) for base in "ACGT"}

    init_comp = count_bases(initial_seq)
    opt_comp = count_bases(optimized_seq)

    print(f"\nNucleotide composition:")
    print(f"  Initial: {init_comp}")
    print(f"  Optimized: {opt_comp}")

    return {
        "mean_improvement": mean_improvement.item(),
        "max_improvement": max_improvement.item(),
        "changes": changes,
        "change_percentage": change_pct,
    }

# Use in your generation script
for i, result in enumerate(results, 1):
    stats = compare_sequences(
        result['initial_sequence'],
        result['sequence'],
        oracle,
        device
    )
```

---

## Step 7: Save Generated Sequences

Export sequences for experimental validation:

```python
import os
from pathlib import Path

def save_results(results, output_dir="generation_outputs"):
    """Save generation results to files."""

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # Save sequences to FASTA
    fasta_path = output_path / "optimized_sequences.fa"
    with open(fasta_path, "w") as f:
        for i, result in enumerate(results, 1):
            f.write(f">sequence_{i}_optimized\n")
            f.write(f"{result['sequence']}\n")

    print(f"Saved {len(results)} sequences to {fasta_path}")

    # Save initial sequences for comparison
    initial_fasta = output_path / "initial_sequences.fa"
    with open(initial_fasta, "w") as f:
        for i, result in enumerate(results, 1):
            if 'initial_sequence' in result:
                f.write(f">sequence_{i}_initial\n")
                f.write(f"{result['initial_sequence']}\n")

    # Save statistics
    stats_path = output_path / "statistics.txt"
    with open(stats_path, "w") as f:
        f.write("Generation Statistics\n")
        f.write("=" * 60 + "\n\n")

        for i, result in enumerate(results, 1):
            f.write(f"Sequence {i}:\n")
            f.write(f"  Initial score: {result.get('initial_score', 'N/A')}\n")
            f.write(f"  Final score: {result.get('final_score', 'N/A')}\n")

            if 'initial_score' in result and 'final_score' in result:
                improvement = result['final_score'] / result['initial_score']
                f.write(f"  Improvement: {improvement:.2f}x\n")

            f.write(f"  Length: {len(result['sequence'])} bp\n")
            f.write("\n")

    print(f"Saved statistics to {stats_path}")

# Use it
save_results(results)
```

---

## Complete Generation Script

Putting it all together:

```python
#!/usr/bin/env python3
"""
Complete sequence generation example with LEDIDI.
Time to run: ~10-15 minutes
"""

import torch
from pathlib import Path
from enhancerdesigner.generating.generator import LedidiGenerator
from enhancerdesigner.data.generate_inputs import RandomSequenceProvider
from enhancerdesigner.models.enformer import load_pretrained_enformer

def main():
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path("generation_outputs")
    output_dir.mkdir(exist_ok=True)

    print("=== LEDIDI Sequence Generation ===\n")
    print(f"Device: {device}")

    # Load oracle
    print("\n1. Loading oracle model...")
    oracle = load_pretrained_enformer()
    oracle = oracle.to(device)
    oracle.eval()
    print("   ✓ Oracle loaded")

    # Create provider
    print("\n2. Creating sequence provider...")
    provider = RandomSequenceProvider(
        length=2048,
        num_sequences=3,
        random_state=42
    )
    print(f"   ✓ Will generate {provider.num_sequences} sequences")

    # Create generator
    print("\n3. Setting up LEDIDI generator...")
    generator = LedidiGenerator(
        model=oracle,
        sequence_provider=provider,
        target_improvement=3.0,
        ledidi_params={
            "max_iter": 100,
            "early_stopping_iter": 20,
            "lr": 0.1,
            "l": 0.01,
            "verbose": True,
            "return_history": True,
        }
    )
    print("   ✓ Generator ready")

    # Run optimization
    print("\n4. Running optimization...")
    print("-" * 60)
    results = generator.generate()
    print("-" * 60)

    # Save results
    print("\n5. Saving results...")
    fasta_path = output_dir / "optimized_sequences.fa"
    with open(fasta_path, "w") as f:
        for i, result in enumerate(results, 1):
            f.write(f">sequence_{i}\n{result['sequence']}\n")
    print(f"   ✓ Saved to {fasta_path}")

    # Print summary
    print("\n6. Summary:")
    for i, result in enumerate(results, 1):
        if 'initial_score' in result and 'final_score' in result:
            improvement = result['final_score'] / result['initial_score']
            print(f"   Sequence {i}: {improvement:.2f}x improvement")

    print("\n✓ Generation complete!")

if __name__ == "__main__":
    main()
```

Save as `generate_complete.py` and run:

```bash
uv run python generate_complete.py
```

---

## Next Steps

- **Experimental Validation**: Test generated sequences in the lab
- **Advanced Generation**: [LEDIDI parameter tuning](../guides/generation/optimization.md)
- **Custom Objectives**: [Define custom scoring functions](../guides/generation/ledidi-basics.md)
- **Integration**: [Combine with training for iterative design](../guides/training/basics.md)

---

## Troubleshooting

### Optimization Not Converging

```python
# Try lower learning rate
generator.ledidi_params["lr"] = 0.05

# Or increase iterations
generator.ledidi_params["max_iter"] = 500
```

### Unrealistic Sequences

```python
# Increase input regularization
generator.ledidi_params["l"] = 0.1  # More regularization

# Or lower target improvement
generator.target_improvement = 2.0  # More modest goal
```

### Slow Generation

```bash
# Use GPU
device = torch.device("cuda")

# Or reduce batch size
generator.ledidi_params["batch_size"] = 1
```

See the [Troubleshooting Guide](../reference/troubleshooting.md) for more solutions.

---

## Summary

You've learned to:

- Set up LEDIDI sequence generation
- Use different sequence providers
- Optimize for specific tracks
- Tune LEDIDI parameters
- Analyze and save results

For production use, see the [Generation Guides](../guides/generation/ledidi-basics.md) for advanced techniques and best practices.
