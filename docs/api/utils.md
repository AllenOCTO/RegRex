# Utils Module

Utility functions and helpers.

## Overview

The `utils` module provides:

- DNA sequence encoding/decoding
- Logging configuration
- Version management
- Visualization utilities

## Sequence Encoding

### One-Hot Encoding

::: enhancerdesigner.utils.sequence_encoding.one_hot_encode
    options:
      show_root_heading: true
      heading_level: 3

### One-Hot Decoding

::: enhancerdesigner.utils.sequence_encoding.one_hot_decode
    options:
      show_root_heading: true
      heading_level: 3

### Integer Encoding

::: enhancerdesigner.utils.sequence_encoding.integer_encode
    options:
      show_root_heading: true
      heading_level: 3

### Integer Decoding

::: enhancerdesigner.utils.sequence_encoding.integer_decode
    options:
      show_root_heading: true
      heading_level: 3

## Logging

::: enhancerdesigner.utils.logger.setup_logger
    options:
      show_root_heading: true
      heading_level: 3

## Versioning

::: enhancerdesigner.utils.versioning
    options:
      show_root_heading: true
      heading_level: 3

## Usage Examples

### Sequence Encoding

```python
from enhancerdesigner.utils.sequence_encoding import (
    one_hot_encode,
    one_hot_decode,
    integer_encode,
    integer_decode,
)
import torch

# DNA sequence
sequence = "ATCGATCG"

# One-hot encode
one_hot = one_hot_encode(sequence)
print(one_hot.shape)  # [8, 4]

# With batch dimension
one_hot_batch = one_hot_encode(sequence, expand_dims=True)
print(one_hot_batch.shape)  # [1, 8, 4]

# Decode back
decoded = one_hot_decode(one_hot)
print(decoded)  # "ATCGATCG"

# Integer encoding (A=0, C=1, G=2, T=3)
integers = integer_encode(sequence)
print(integers)  # tensor([0, 3, 1, 2, 0, 3, 1, 2])

# Decode integers
decoded_int = integer_decode(integers)
print(decoded_int)  # "ATCGATCG"
```

### Handling Ambiguous Bases

```python
# Ambiguous base 'N' is encoded as all zeros
sequence_with_n = "ATNGC"
encoded = one_hot_encode(sequence_with_n)

# A=[1,0,0,0], T=[0,0,0,1], N=[0,0,0,0], G=[0,0,1,0], C=[0,1,0,0]
print(encoded)
```

### Batch Processing

```python
import torch

# Encode multiple sequences
sequences = ["ATCG", "GCTA", "TGCA"]

# Encode each and stack
encoded_list = [one_hot_encode(seq) for seq in sequences]
batch = torch.stack(encoded_list, dim=0)
print(batch.shape)  # [3, 4, 4]

# Decode batch
for i in range(batch.shape[0]):
    decoded = one_hot_decode(batch[i])
    print(f"Sequence {i+1}: {decoded}")
```

### Using with Models

```python
from enhancerdesigner.models.enformer import load_pretrained_enformer
from enhancerdesigner.utils.sequence_encoding import one_hot_encode
import torch

# Load model
model = load_pretrained_enformer()
model.eval()

# Prepare sequence
sequence = "ATCG" * 49152  # 196,608 bp
encoded = one_hot_encode(sequence, expand_dims=True)  # [1, 196608, 4]

# Make prediction
with torch.no_grad():
    predictions = model(encoded)

print(f"Predictions shape: {predictions.shape}")
```

### Reverse Complement

```python
def reverse_complement(sequence):
    """Get reverse complement of DNA sequence."""
    complement = {"A": "T", "T": "A", "G": "C", "C": "G", "N": "N"}
    return "".join(complement[base] for base in reversed(sequence))

# Example
seq = "ATCGATCG"
rev_comp = reverse_complement(seq)
print(f"Original: {seq}")
print(f"Rev comp: {rev_comp}")  # CGATCGAT
```

### GC Content

```python
def gc_content(sequence):
    """Calculate GC content (%)."""
    gc_count = sequence.count("G") + sequence.count("C")
    return (gc_count / len(sequence)) * 100

# Example
seq = "ATCGATCG"
gc = gc_content(seq)
print(f"GC content: {gc:.1f}%")  # 50.0%
```

## Encoding Scheme

### One-Hot Encoding

| Base | One-Hot Vector |
|------|---------------|
| A    | [1, 0, 0, 0]  |
| C    | [0, 1, 0, 0]  |
| G    | [0, 0, 1, 0]  |
| T    | [0, 0, 0, 1]  |
| N    | [0, 0, 0, 0]  |

### Integer Encoding

| Base | Integer |
|------|---------|
| A    | 0       |
| C    | 1       |
| G    | 2       |
| T    | 3       |
| N    | 4       |

## Common Pitfalls

### Incorrect Dimensions

```python
# Wrong: sequence as string directly to model
sequence = "ATCG"
# model(sequence)  # Error!

# Correct: encode first
encoded = one_hot_encode(sequence, expand_dims=True)
predictions = model(encoded)  # Works!
```

### Case Sensitivity

```python
# Encoding is case-insensitive
seq_upper = "ATCG"
seq_lower = "atcg"

encoded_upper = one_hot_encode(seq_upper)
encoded_lower = one_hot_encode(seq_lower)

print(torch.all(encoded_upper == encoded_lower))  # True
```

### Invalid Characters

```python
# Invalid characters are treated as 'N' (all zeros)
sequence_with_invalid = "ATCGXYZ"
encoded = one_hot_encode(sequence_with_invalid)

# X, Y, Z will be encoded as [0, 0, 0, 0]
```

## See Also

- [Inference Example](../examples/01-inference.md): Using sequence encoding
- [Generation Example](../examples/03-generation.md): Encoding for generation
- [Core Concepts](../getting-started/core-concepts.md): Data formats
