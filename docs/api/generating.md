# Generating Module

Sequence generation with LEDIDI optimization.

## Overview

The `generating` module provides:

- LEDIDI (Likelihood-free Evolutionary Design with Informative Priors) implementation
- Sequence optimization for enhancer design
- Custom callback support for logging
- Integration with oracle models (Enformer)

## Generator

### LedidiGenerator

::: enhancerdesigner.generating.generator.LedidiGenerator
    options:
      show_root_heading: true
      heading_level: 3

### LedidiWithCallback

::: enhancerdesigner.generating.generator.LedidiWithCallback
    options:
      show_root_heading: true
      heading_level: 3

## Usage Examples

### Basic Generation

```python
from enhancerdesigner.generating.generator import LedidiGenerator
from enhancerdesigner.data.generate_inputs import RandomSequenceProvider
from enhancerdesigner.models.enformer import load_pretrained_enformer

# Load oracle model
oracle = load_pretrained_enformer()
oracle.eval()

# Create sequence provider
provider = RandomSequenceProvider(
    length=2048,
    num_sequences=5,
    random_state=42
)

# Create generator
generator = LedidiGenerator(
    model=oracle,
    sequence_provider=provider,
    target_improvement=3.0,
    ledidi_params={
        "max_iter": 100,
        "early_stopping_iter": 20,
        "lr": 0.1,
        "l": 0.01,
    }
)

# Run optimization
results = generator.generate()

for i, result in enumerate(results, 1):
    print(f"Sequence {i}:")
    print(f"  Initial score: {result['initial_score']:.4f}")
    print(f"  Final score: {result['final_score']:.4f}")
    print(f"  Improvement: {result['final_score'] / result['initial_score']:.2f}x")
```

### Custom Scoring Function

```python
import torch

# Define custom scoring function
def custom_score_fn(model_output):
    """
    Score sequences based on custom criteria.

    Args:
        model_output: Model predictions

    Returns:
        scores: Higher is better (will be negated for loss)
    """
    # Example: Maximize center bin, specific tracks
    if isinstance(model_output, torch.Tensor):
        # Assuming output is [batch, bins, tracks]
        center_bin = model_output.shape[1] // 2
        center_preds = model_output[:, center_bin, :]

        # Focus on specific tracks (e.g., tracks 0-10)
        target_tracks = center_preds[:, :10]
        scores = target_tracks.mean(dim=1)

        return scores
    else:
        # Handle other output types
        return model_output

# Wrap model with custom scoring
class ScoredModel(torch.nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model

    def forward(self, x):
        output = self.base_model(x)
        scores = custom_score_fn(output)
        return scores

oracle_scored = ScoredModel(oracle)

# Use with generator
generator = LedidiGenerator(
    model=oracle_scored,
    sequence_provider=provider,
    target_improvement=2.0,
)

results = generator.generate()
```

### With W&B Logging

```python
import wandb
from enhancerdesigner.generating.generator import LedidiGenerator

# Initialize W&B
wandb.init(project="enhancer-generation", name="ledidi-run-1")

# Custom callback for logging
def wandb_callback(iteration, losses):
    """Log optimization progress to W&B."""
    wandb.log({
        "iteration": iteration,
        "total_loss": losses.get("total", 0),
        "output_loss": losses.get("output", 0),
        "input_loss": losses.get("input", 0),
    })

# Create generator with callback
generator = LedidiGenerator(
    model=oracle,
    sequence_provider=provider,
    target_improvement=3.0,
    ledidi_params={
        "max_iter": 100,
        "verbose": True,
    },
    # Note: pass callback if generator supports it
)

results = generator.generate()

# Log final results
for i, result in enumerate(results):
    wandb.log({
        f"sequence_{i}_improvement": result['final_score'] / result['initial_score'],
        f"sequence_{i}_final_score": result['final_score'],
    })

wandb.finish()
```

### Advanced Configuration

```python
# Fine-grained parameter control
generator = LedidiGenerator(
    model=oracle,
    sequence_provider=provider,
    target_improvement=4.0,
    ledidi_params={
        # Optimization
        "max_iter": 1000,
        "early_stopping_iter": 100,
        "lr": 0.1,

        # Regularization
        "l": 0.01,  # Input loss weight

        # Efficiency
        "batch_size": 4,
        "n_repeats": 1,
        "n_samples": 1,

        # Logging
        "verbose": True,
        "return_history": True,
    }
)

results = generator.generate()

# Access optimization history
for result in results:
    if 'history' in result:
        history = result['history']
        print(f"Iterations: {len(history['total_loss'])}")
        print(f"Final loss: {history['total_loss'][-1]:.4f}")
```

## Configuration

### Generator Config

```yaml
# conf/generator/ledidi.yaml
_target_: enhancerdesigner.generating.generator.LedidiGenerator
target_improvement: 4.0
ledidi_params:
  n_repeats: 1
  n_samples: 1
  l: 0.01
  verbose: true
  max_iter: 1000
  early_stopping_iter: 100
  lr: 0.1
  batch_size: 2
  return_history: true
```

## Parameter Guidelines

### Learning Rate (lr)

- **0.01-0.05**: Slow, stable convergence
- **0.1**: Balanced (recommended)
- **0.2-0.5**: Fast, may be unstable

### Input Loss Weight (l)

- **0.001-0.005**: More optimized, less realistic
- **0.01**: Balanced (recommended)
- **0.05-0.1**: More realistic, less optimized

### Target Improvement

- **2.0**: Modest, realistic
- **3.0-4.0**: Balanced (recommended)
- **10.0+**: Aggressive, may be unrealistic

## See Also

- [Generation Example](../examples/03-generation.md): Complete generation workflow
- [Generation Guides](../guides/generation/ledidi-basics.md): LEDIDI fundamentals
- [Sequence Providers](data.md#sequence-providers): Different input sources
