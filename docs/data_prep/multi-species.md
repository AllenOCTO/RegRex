# Creating multi-species zarr datasets

At this point you should have already processed the data according to the instunctions and processing steps in `enhancer-designer-data` repository. 

After the pipeline completes, proceed with zarr dataset creation:

### 1. Index FASTA Files

Ensure FASTA files are indexed:

```bash
for species in calJac4 hg38 rheMac10; do
  if [ ! -f /data/datasets/sequence_models/genomes/fasta/${species}.fa.fai ]; then
    echo "Indexing ${species}.fa"
    docker run -v /data/:/data \
      quay.io/biocontainers/samtools:1.22.1--h96c455f_0 \
      samtools faidx /data/datasets/sequence_models/genomes/fasta/${species}.fa
  fi
done
```

### 2. Generate Zarr configuration

```bash
cd ~/github/EnhancerDesigner

# Edit scripts/generate_zarr_config.py to set paths, then:
uv run python scripts/generate_zarr_config.py
```

This creates zarr build config files at `conf/preprocess/build_dataset/overlap.yaml`.

I then manually edited the config to remove low-quality marmoset SMC cell type.

<details>
<summary>Example output of Zarr config generation</summary>

```console
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | Homo_sapiens: 60 cell types
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | Macaca_mulatta: 58 cell types
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | Callithrix_jacchus: 55 cell types
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | ================================================================================
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | CONFIG SUMMARY
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | ================================================================================
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | Saved config to: conf/preprocess/build_dataset/overlap.yaml
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | Total species: 3
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | ================================================================================
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | CELL TYPE ANALYSIS
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | ================================================================================
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | Total unique cell types: 61
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | Cell type overlap patterns:
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | --------------------------------------------------------------------------------
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   All 3 species                           :  52 cell types
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   Homo_sapiens + Macaca_mulatta           :   5 cell types
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   Homo_sapiens + Callithrix_jacchus       :   2 cell types
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   Macaca_mulatta + Callithrix_jacchus     :   1 cell types
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   Homo_sapiens                            :   1 cell types
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | Conserved cell types (n=52):
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | --------------------------------------------------------------------------------
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   • AMY-SLEA-BNST_GABA
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   • Astrocyte
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   • BAM
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   • BF_SKOR1_Glut
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   • COP
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   • Endo
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   • Ependymal
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   • GPe-NDB-SI_LHX6-LHX8-GBX1_GABA
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   • GPe_MEIS2-SOX6_GABA
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   • GPe_SOX6-CTXND1_GABA
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   ... and 42 more
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | Species-specific cell types:
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | --------------------------------------------------------------------------------
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   Homo_sapiens        :   1 unique cell types
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |     • B_cells
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   Macaca_mulatta      :   0 unique cell types
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     |   Callithrix_jacchus  :   0 unique cell types
2025-10-25 10:48:33 | squalus.tail2acc6.ts.net | __main__ | INFO     | ================================================================================
```

</details>

### 3. Build Zarr Dataset

```bash
# Full dataset
uv run python -m enhancerdesigner.data.zarr_build preprocess=overlap_build
```

Because the calJac4 chromosomes in HAL are different than in fasta, I need to also remap the graph.

```bash
uv run python scripts/remap_orthology_graph.py \
  --input-graph /data/datasets/sequence_models/alignments/3species_196kb_overlap/results/orthology_graph.pkl \
  --mapping-file /data/datasets/sequence_models/genomes/calJac4_hal_to_fasta_mapping.tsv \
  --species Callithrix_jacchus \
  --output-graph /data/datasets/sequence_models/alignments/3species_196kb_overlap/results/orthology_graph_remapped.pkl
```

<details>
<summary>Example output of remapping</summary>

```console
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     | Loading orthology graph from: /data/datasets/sequence_models/alignments/3species_196kb_nonoverlap/results/orthology_graph.pkl
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     | Loaded graph with 40,627 nodes
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     | Loading chromosome mapping from: /data/datasets/sequence_models/genomes/calJac4_hal_to_fasta_mapping.tsv
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     | Loaded 1233 chromosome mappings
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     |
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     | ================================================================================
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     | REMAPPING ORTHOLOGY GRAPH
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     | ================================================================================
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     | Target species: Callithrix_jacchus
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     | Input nodes: 40,627
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     | Input edges: 39,829
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     |
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     |
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     | Remapping statistics:
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     |   Nodes remapped:  13,070
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     |   Nodes removed:   0
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     |   Nodes unchanged: 27,557
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     |   Edges kept:      39,829
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     |   Edges removed:   0
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     |
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     | Output graph:
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     |   Nodes: 40,627
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     |   Edges: 39,829
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     |
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     | ================================================================================
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     | SAVING REMAPPED GRAPH
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     | ================================================================================
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     | Saved remapped graph to: /data/datasets/sequence_models/alignments/3species_196kb_nonoverlap/results/orthology_graph_remapped.pkl
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     |
2025-10-15 03:42:49 | squalus.tail2acc6.ts.net | __main__ | INFO     | ✓ Remapping complete!
```

</details>

### 4. Build orthology index and splits

And for overlapping dataset:

> [!IMPORTANT]
> I had to fix a bug in `build_orthology_index.py` related to handling overlapping windows before running this step. Now, that I included the edges between overlapping windows in the orthology graph, I will avoid data leakage. That, however, generated a big problem as there are now only very little disconnected components in the graph, making the splitting in the proportions of 80 10 and 10 impossible. There is only one way to split the data without leakage -- and that creates much smaller validation and test sets (Sequence counts: train=83218 (93.3%), val=4062 (4.6%), test=1953 (2.2%)). I am choosing to proceed with those splits for now, as there are other issues needing attention. But this would need to be revisited later.

```bash
uv run python scripts/build_orthology_index.py \
  --zarr-root /scratch1/basal_ganglia_overlap/dataset.zarr \
  --orthology-graph /data/datasets/sequence_models/alignments/3species_196kb_overlap/results/orthology_graph_remapped.pkl \
  --species Homo_sapiens Macaca_mulatta Callithrix_jacchus \
  --output-dir /scratch1/basal_ganglia_overlap/index \
  --split-ratios 0.8 0.1 0.1 \
  --overlap-threshold-percent 30.0 \
  --seed 42 2>&1 | tee /scratch1/basal_ganglia_overlap/index/split.log
```

This creates train/val/test splits that respect orthology relationships.

<details>
<summary>Orthology graph details</summary>

```console
2025-11-12 11:35:45 | kraken.tail2acc6.ts.net | __main__ | INFO     | ================================================================================
2025-11-12 11:35:45 | kraken.tail2acc6.ts.net | __main__ | INFO     | BUILDING ORTHOLOGY INDEX
2025-11-12 11:35:45 | kraken.tail2acc6.ts.net | __main__ | INFO     | ================================================================================
2025-11-12 11:35:45 | kraken.tail2acc6.ts.net | __main__ | INFO     | Zarr root: /scratch1/basal_ganglia_overlap/dataset.zarr
2025-11-12 11:35:45 | kraken.tail2acc6.ts.net | __main__ | INFO     | Orthology graph: /data/datasets/sequence_models/alignments/3species_196kb_overlap/results/orthology_graph_remapped.pkl
2025-11-12 11:35:45 | kraken.tail2acc6.ts.net | __main__ | INFO     | Species: Homo_sapiens, Macaca_mulatta, Callithrix_jacchus
2025-11-12 11:35:45 | kraken.tail2acc6.ts.net | __main__ | INFO     | Output directory: /scratch1/basal_ganglia_overlap/index
2025-11-12 11:35:45 | kraken.tail2acc6.ts.net | __main__ | INFO     | 
2025-11-12 11:35:45 | kraken.tail2acc6.ts.net | __main__ | INFO     | Loaded orthology graph with 82122 nodes, 87174 edges
2025-11-12 11:35:45 | kraken.tail2acc6.ts.net | __main__ | INFO     | 
2025-11-12 11:35:45 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     | Building orthology index for 3 species
2025-11-12 11:35:45 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Homo_sapiens: 31426 windows
2025-11-12 11:35:45 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Macaca_mulatta: 29739 windows
2025-11-12 11:35:45 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Callithrix_jacchus: 28643 windows
2025-11-12 11:35:45 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     | 
2025-11-12 11:35:45 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     | Adding within-species overlap edges (threshold ≥30.0%)...
2025-11-12 11:35:48 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Homo_sapiens: added 31,402 overlap edges
2025-11-12 11:35:50 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Macaca_mulatta: added 29,119 overlap edges
2025-11-12 11:35:52 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Callithrix_jacchus: added 28,618 overlap edges
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     | Orthology mapping statistics:
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Homo_sapiens: 31426/31426 (100.0%) mapped, 0 unmapped
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Macaca_mulatta: 29173/29739 (98.1%) mapped, 566 unmapped
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Callithrix_jacchus: 28643/28643 (100.0%) mapped, 0 unmapped
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     | Found 37 orthology groups
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Size range: 2.0-83218.0
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Median size: 2.0
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     | Component composition:
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Macaca_mulatta: 31 groups
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Callithrix_jacchus, Homo_sapiens, Macaca_mulatta: 4 groups
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Callithrix_jacchus: 2 groups
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | __main__ | INFO     | 
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | __main__ | INFO     | ================================================================================
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | __main__ | INFO     | CREATING SPLITS
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | __main__ | INFO     | ================================================================================
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     | Creating splits with ratios (0.8, 0.1, 0.1), seed=42
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     | Found 37 components (min_size=1)
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     | Total sequences: 89233
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     | Component size distribution: min=2, max=83218, median=2.0
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     | Split into 1 train, 1 val, 35 test components
2025-11-12 11:35:54 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     | Sequence counts: train=83218 (93.3%), val=4062 (4.6%), test=1953 (2.2%)
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     | train:
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Homo_sapiens: 29473 sequences
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Macaca_mulatta: 27095 sequences
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Callithrix_jacchus: 26634 sequences
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     | val:
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Homo_sapiens: 1356 sequences
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Macaca_mulatta: 1354 sequences
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Callithrix_jacchus: 1352 sequences
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     | test:
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Homo_sapiens: 597 sequences
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Macaca_mulatta: 724 sequences
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     |   Callithrix_jacchus: 628 sequences
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     | 
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     | ================================================================================
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     | SAVING OUTPUTS
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     | ================================================================================
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | enhancerdesigner.data.orthology | INFO     | Saved orthology index to /scratch1/basal_ganglia_overlap/index/orthology_index.pkl
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     | Saved splits to /scratch1/basal_ganglia_overlap/index/splits.pkl
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     | Saved metadata to /scratch1/basal_ganglia_overlap/index/metadata.yaml
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     | 
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     | ================================================================================
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     | SUMMARY
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     | ================================================================================
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     | Files created:
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     |   - /scratch1/basal_ganglia_overlap/index/orthology_index.pkl
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     |   - /scratch1/basal_ganglia_overlap/index/splits.pkl
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     |   - /scratch1/basal_ganglia_overlap/index/metadata.yaml
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     | 
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     | Split summary:
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     |   train: 83,202 sequences
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     |   val: 4,062 sequences
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     |   test: 1,949 sequences
2025-11-12 11:36:59 | kraken.tail2acc6.ts.net | __main__ | INFO     | ================================================================================
```

</details>
