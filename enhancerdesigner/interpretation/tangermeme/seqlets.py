import torch
import numpy as np
import pandas as pd
from tangermeme.seqlet import recursive_seqlets
from tangermeme.annotate import annotate_seqlets
from tangermeme.io import read_meme

def analyze_seqlets(X_seq, X_attr, motifs_file):
    """
    Analyze seqlets from attributions and annotate them with known motifs.

    Args:
        X_seq: torch.Tensor or numpy.ndarray, shape=(-1, length, num_features)
            The original input sequences (e.g., one-hot encoded) for each example.
    
        X_attr: torch.Tensor or numpy.ndarray, shape=(-1, length, num_features)
            Attributions for each position in each example.

        motifs_file: str
            The filename of the MEME-formatted file to read in. Used by 
            tangermeme.io.read_meme to read in motifs of interest.
    Returns:
        seqlets: pandas.DataFrame
            DataFrame containing seqlet information with columns:
            example_idx, start, end, attribution, p-value
        motif_idxs: Motif indices for each seqlet (or None if annotation fails)
        motif_pvalues: P-values for motif matches (or None if annotation fails)
    """

    # Sum across features dimension to get (batch, length) shape
    # recursive_seqlets expects 2D tensor: (batch, length)
    # Handle both torch tensors and numpy arrays
    if isinstance(X_attr, torch.Tensor):
        X_attr_summed = X_attr.sum(dim=2)
    elif isinstance(X_attr, np.ndarray):
        X_attr_summed = X_attr.sum(axis=2)
    else:
        raise TypeError(f"X_attr must be torch.Tensor or numpy.ndarray, got {type(X_attr)}")
    
    # Run seqlets analysis, handling edge cases in the underlying library
    try:
        seqlets = recursive_seqlets(X_attr_summed)
    except (ZeroDivisionError, ValueError) as e:
        # tangermeme's recursive_seqlets can hit edge cases with certain data patterns
        # Return empty DataFrame in this case (same as when no seqlets are found)
        print(f"Warning: Seqlet calling encountered edge case: {e}")
        print("Returning empty seqlets DataFrame.")
        seqlets = pd.DataFrame(columns=['example_idx', 'start', 'end', 'attribution', 'p-value'])
    
    # Try to annotate seqlets with motifs, but handle errors gracefully
    motif_idxs, motif_pvalues = None, None
    try:
        motifs = read_meme(motifs_file)
        motif_idxs, motif_pvalues = annotate_seqlets(X_seq, seqlets, motifs)
    except Exception as e:
        print(f"Warning: Motif annotation failed with error: {e}")
        print("Continuing with seqlets analysis without motif annotation.")

    return seqlets, motif_idxs, motif_pvalues