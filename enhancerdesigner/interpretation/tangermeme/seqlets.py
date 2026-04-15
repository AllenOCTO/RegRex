import numpy as np
import pandas as pd
import torch
from tangermeme.io import read_meme
from tangermeme.seqlet import recursive_seqlets, tfmodisco_seqlets

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


def _annotate_seqlets_numpy(X_seq, seqlets, motifs, max_seqlets=500):
    """Annotate seqlets against a motif database using a vectorized numpy PWM scan.

    Replaces tangermeme's `annotate_seqlets` which calls a broken numba kernel.
    For each seqlet, uses numpy correlate to find the best-matching JASPAR motif
    by maximum log-odds score. Only annotates `max_seqlets` top-attribution seqlets
    to keep runtime tractable.

    Args:
        X_seq: torch.Tensor, shape=(n, length, 4) — one-hot, channels-last.
        seqlets: DataFrame with columns example_idx, start, end, attribution.
        motifs: dict returned by tangermeme.io.read_meme — {name: (4, L) tensor}.
        max_seqlets: cap on how many seqlets to annotate (top by attribution).

    Returns:
        idxs: torch.Tensor, shape=(n_seqlets, 1) — best motif index (-1 = not annotated).
        motif_names: list[str] — motif name per seqlet ('' = not annotated).
    """
    if isinstance(X_seq, torch.Tensor):
        X_np = X_seq.cpu().numpy().astype(np.float32)  # (n, length, 4)
    else:
        X_np = np.array(X_seq, dtype=np.float32)

    motif_names_list = list(motifs.keys())
    motif_pwms = []
    for pwm in motifs.values():
        if isinstance(pwm, torch.Tensor):
            pwm = pwm.cpu().numpy()
        pwm = np.array(pwm, dtype=np.float32)
        pwm = np.maximum(pwm, 1e-6)
        pwm = pwm / pwm.sum(axis=0, keepdims=True)
        motif_pwms.append(np.log2(pwm / 0.25).T)  # (L_motif, 4)

    # Sort seqlets by attribution descending, only annotate the top max_seqlets
    annotate_idx = (
        seqlets["attribution"]
        .nlargest(min(max_seqlets, len(seqlets)))
        .index
    )
    annotate_set = set(annotate_idx)

    best_idxs = np.full(len(seqlets), -1, dtype=np.int32)
    best_names = [""] * len(seqlets)

    logger.info(f"Annotating top {len(annotate_set)} seqlets against {len(motif_pwms)} motifs...")
    for pos, (df_idx, row) in enumerate(seqlets.iterrows()):
        if df_idx not in annotate_set:
            continue
        ex = int(row["example_idx"])
        start = int(row["start"])
        end = int(row["end"])
        seq = X_np[ex, start:end, :]  # (seqlet_len, 4)

        best_score = -np.inf
        best_m = -1
        for m_idx, pwm in enumerate(motif_pwms):  # pwm: (L_motif, 4)
            m_len = pwm.shape[0]
            s_len = seq.shape[0]
            if s_len < m_len:
                score = float(np.sum(seq * pwm[:s_len]))
            else:
                # Sliding dot product via stride trick
                n_pos = s_len - m_len + 1
                scores = np.array([
                    np.dot(seq[i : i + m_len].ravel(), pwm.ravel())
                    for i in range(n_pos)
                ])
                score = float(scores.max())
            if score > best_score:
                best_score = score
                best_m = m_idx

        if best_m >= 0:
            best_idxs[pos] = best_m
            best_names[pos] = motif_names_list[best_m]

    idxs = torch.tensor(best_idxs, dtype=torch.int32).unsqueeze(1)
    return idxs, best_names


def analyze_seqlets(
    X_seq,
    X_attr,
    motifs_file,
    method: str = "recursive",
    additional_flanks: int = 0,
    threshold: float = 0.01,
    min_seqlet_len: int = 4,
    max_seqlet_len: int = 25,
    window_size: int = 21,
    flank: int = 10,
):
    """
    Analyze seqlets from attributions and annotate them with known motifs.

    Args:
        X_seq: torch.Tensor or numpy.ndarray, shape=(-1, length, num_features)
            The original input sequences (e.g., one-hot encoded) for each example.
        X_attr: torch.Tensor or numpy.ndarray, shape=(-1, length, num_features)
            Attributions for each position in each example.
        motifs_file: str
            The filename of the MEME-formatted file to read in (optional).
        method: Seqlet calling algorithm. One of:
            - "recursive" (default): tangermeme recursive_seqlets, fewer false positives,
              conservative boundaries. Good for general-purpose use.
            - "tfmodisco": TF-MoDISco seqlet calling, longer seqlets with more flanking
              context, adaptive thresholds. Better as input for clustering / pattern
              discovery. May overcall seqlets on clean sequences.
        additional_flanks: (recursive only) Extra bp added to each side of called seqlets.
        threshold: (recursive only) p-value threshold for seqlet calling (default 0.01).
        min_seqlet_len: (recursive only) Minimum seqlet length (default 4).
        max_seqlet_len: (recursive only) Maximum seqlet length (default 25).
        window_size: (tfmodisco only) Attribution summing window (default 21). Smaller
            values give shorter seqlets but more false positives.
        flank: (tfmodisco only) Extra bp added around each seqlet core (default 10).
    Returns:
        seqlets: pandas.DataFrame
            DataFrame with columns: example_idx, start, end, attribution, [p-value]
        motif_idxs: Motif indices for each seqlet (or None if annotation fails)
        motif_pvalues: P-values for motif matches (or None if annotation fails)
    """
    if isinstance(X_attr, torch.Tensor):
        X_attr_summed = X_attr.sum(dim=2)
    elif isinstance(X_attr, np.ndarray):
        X_attr_summed = X_attr.sum(axis=2)
    else:
        raise TypeError(f"X_attr must be torch.Tensor or numpy.ndarray, got {type(X_attr)}")

    # Seqlet callers must run on CPU to avoid device mismatches when tangermeme
    # creates internal tensors. Keep as a CPU torch.Tensor (tfmodisco requires Tensor;
    # recursive also accepts numpy, but CPU Tensor is fine for both).
    if isinstance(X_attr_summed, torch.Tensor):
        X_attr_summed = X_attr_summed.cpu()
    else:
        X_attr_summed = torch.from_numpy(X_attr_summed)

    seqlets = pd.DataFrame()
    if method == "tfmodisco":
        # torch.quantile (used internally by tfmodisco_seqlets) fails for tensors
        # larger than ~16.7M elements. With Enformer's 196608 bp windows the safe
        # cap is floor(16_000_000 / 196608) = 81 sequences.
        _MAX_TFMODISCO_SEQS = 16_000_000 // X_attr_summed.shape[-1]
        subsample_idx = None
        if X_attr_summed.shape[0] > _MAX_TFMODISCO_SEQS:
            logger.warning(
                f"tfmodisco_seqlets: {X_attr_summed.shape[0]} sequences exceed the "
                f"torch.quantile element limit. Subsampling to {_MAX_TFMODISCO_SEQS} "
                f"sequences for seqlet calling (attributions are still computed for all)."
            )
            subsample_idx = torch.randperm(X_attr_summed.shape[0])[:_MAX_TFMODISCO_SEQS]
            X_attr_summed = X_attr_summed[subsample_idx]

        seqlets = tfmodisco_seqlets(
            X_attr_summed,
            window_size=window_size,
            flank=flank,
            device='cpu',
        )

        # tfmodisco returns example_idx values in [0, n_subsampled). Remap them back
        # to the original sequence indices so that downstream annotation and plotting
        # access the correct sequences.
        if subsample_idx is not None and len(seqlets) > 0:
            seqlets = seqlets.copy()
            seqlets["example_idx"] = subsample_idx[seqlets["example_idx"].values.astype(int)].numpy()
    else:  # recursive (default)
        try:
            seqlets = recursive_seqlets(
                X_attr_summed,
                additional_flanks=additional_flanks,
                threshold=threshold,
                min_seqlet_len=min_seqlet_len,
                max_seqlet_len=max_seqlet_len,
            )
        except (ZeroDivisionError, ValueError) as e:
            logger.warning(f"recursive_seqlets encountered edge case: {e} — returning empty DataFrame.")
            seqlets = pd.DataFrame(columns=["example_idx", "start", "end", "attribution", "p-value"])

    motif_idxs, motif_pvalues = None, None
    try:
        if motifs_file and len(seqlets) > 0:
            motifs = read_meme(motifs_file)
            motif_names = list(motifs.keys())
            motif_idxs, best_names = _annotate_seqlets_numpy(X_seq, seqlets, motifs)
            seqlets = seqlets.copy()
            seqlets["motif_idx"] = motif_idxs.squeeze(1).numpy()
            seqlets["motif_name"] = best_names
    except Exception as e:
        logger.warning(f"Motif annotation failed: {e} — continuing without motif annotation.")

    return seqlets, motif_idxs, motif_pvalues
