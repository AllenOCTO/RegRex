# Utils Module

Utility functions and helpers for sequence encoding and processing.

## Overview

The `utils` module provides:

- DNA sequence encoding/decoding
- One-hot encoding for PyTorch and NumPy
- Sequence validation
- Logging configuration

## Sequence Encoding

### Key Functions

- **`seq_to_one_hot_numpy(seq)`**: Convert DNA sequence to one-hot NumPy array
- **`seq_to_one_hot_torch(seq)`**: Convert DNA sequence to one-hot PyTorch tensor
- **`one_hot_to_seq_torch(one_hot)`**: Convert one-hot tensor back to DNA sequence
- **`seq_to_indices(seq)`**: Convert DNA to integer indices (A=0, C=1, G=2, T=3)
- **`indices_to_seq(indices)`**: Convert integer indices back to DNA

### Encoding Scheme details

| Base | Index | One-Hot |
|------|-------|---------|
| A    | 0     | [1,0,0,0] |
| C    | 1     | [0,1,0,0] |
| G    | 2     | [0,0,1,0] |
| T    | 3     | [0,0,0,1] |
| N    | 4     | [0,0,0,0] |

## Usage Examples

### Sequence encoding details

```python
from enhancerdesigner.utils.sequence_encoding import (
    seq_to_one_hot_torch,
    one_hot_to_seq_torch,
    seq_to_indices,
    indices_to_seq,
)
import torch

# DNA sequence
sequence = "ATCGATCG"

# One-hot encode to PyTorch tensor
one_hot = seq_to_one_hot_torch(sequence)  # [4, 8] with channels_first=True
print(one_hot.shape)

# Decode back
decoded = one_hot_to_seq_torch(one_hot)
print(decoded)  # "ATCGATCG"

# Integer encoding (A=0, C=1, G=2, T=3)
import numpy as np
indices = seq_to_indices(sequence)
print(indices)  # array([0, 3, 1, 2, 0, 3, 1, 2])

# Decode integers
decoded_int = indices_to_seq(indices)
print(decoded_int)  # "ATCGATCG"
```

### Handling Ambiguous Bases

```python
from enhancerdesigner.utils.sequence_encoding import seq_to_one_hot_torch

# Ambiguous base 'N' is encoded as all zeros
sequence_with_n = "ATNGC"
encoded = seq_to_one_hot_torch(sequence_with_n)

# A=[1,0,0,0], T=[0,0,0,1], N=[0,0,0,0], G=[0,0,1,0], C=[0,1,0,0]
print(encoded)
```

### Batch Processing

```python
from enhancerdesigner.utils.sequence_encoding import seq_to_one_hot_torch, one_hot_to_seq_torch
import torch

# Encode multiple sequences
sequences = ["ATCG", "GCTA", "TGCA"]

# Encode each and stack
encoded_list = [seq_to_one_hot_torch(seq, channels_first=False) for seq in sequences]
batch = torch.stack(encoded_list, dim=0)
print(batch.shape)  # [3, 4, 4]

# Decode batch
for i in range(batch.shape[0]):
    decoded = one_hot_to_seq_torch(batch[i], channels_first=False)
    print(f"Sequence {i+1}: {decoded}")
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
from enhancerdesigner.utils.sequence_encoding import seq_to_one_hot_torch

# Wrong: sequence as string directly to model
sequence = "ATCG"
# model(sequence)  # Error!

# Correct: encode first
encoded = seq_to_one_hot_torch(sequence).unsqueeze(0)  # Add batch dimension
predictions = model(encoded)  # Works!
```

### Case Sensitivity

```python
from enhancerdesigner.utils.sequence_encoding import seq_to_one_hot_torch
import torch

# Encoding is case-insensitive
seq_upper = "ATCG"
seq_lower = "atcg"

encoded_upper = seq_to_one_hot_torch(seq_upper)
encoded_lower = seq_to_one_hot_torch(seq_lower)

print(torch.all(encoded_upper == encoded_lower))  # True
```

### Invalid Characters

```python
from enhancerdesigner.utils.sequence_encoding import seq_to_one_hot_torch

# Invalid characters are treated as 'N' (all zeros)
sequence_with_invalid = "ATCGXYZ"
encoded = seq_to_one_hot_torch(sequence_with_invalid)

# X, Y, Z will be encoded as [0, 0, 0, 0]
```

## See Also

- [Inference Example](../examples/01-inference.md): Using sequence encoding
- [Generation Example](../examples/03-generation.md): Encoding for generation
- [Core Concepts](../getting-started/core-concepts.md): Data formats
