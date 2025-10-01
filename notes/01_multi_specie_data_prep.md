
1. Download the docker image with `cactus` installed:

   ```bash
   docker pull quay.io/comparative-genomics-toolkit/cactus:v3.0.0-gpu
   ```

2. Prepare your input data:
   - Ensure you have your genome sequences in soft-masked FASTA format.

Make sure fasta files don't have spaces in the headers, replace them with underscores if necessary.

```bash
awk 'BEGIN{OFS=""}
     /^>/ { split(substr($0,2), a, /[ \t]/); print ">" a[1]; next }
           { print }' input.fa > output_clean.fa
```

Make sure there are no spaces in headers and names are unique.

```bash
awk '/^>/{print substr($0,2)}' output_clean.fa | grep -E '[[:space:]]' || echo "no-spaces-ok"
awk '/^>/{print substr($0,2)}' output_clean.fa | sort | uniq -d | head || echo "unique-ok"

```

- Create a guide tree in Newick format representing the evolutionary relationships among your species.

Example guide tree for human (hg38), macaque (rheMac10), and marmoset (calJac4):

```
((hg38:0.02, rheMac10:0.02):0.02, calJac4:0.04);

hg38    /data/datasets/sequence_models/genomes/hg38.fa
calJac4 /data/datasets/sequence_models/genomes/calJac4.fa
rheMac10        /data/datasets/sequence_models/genomes/rheMac10.clean.fa
```

3. Run `cactus` to prepare the HAL file:

```bash
BASE_DIR=/data/datasets/sequence_models

docker run -it --gpus all \
  -v /data/:/data \
  -v /home/kasia/cactus_tmp:/work \
  -e TMPDIR=/work \
  quay.io/comparative-genomics-toolkit/cactus:v3.0.0-gpu \
  cactus-prepare ${BASE_DIR}/hal/human-macaque-marmoset.seq \
    --outDir   ${BASE_DIR}/hal/human-macaque-marmoset \
    --jobStore ${BASE_DIR}/hal/human-macaque-marmoset/jobstore \
    --gpu \
    --preprocessCores 1 \
    --alignCores 2 \
    --preprocessMemory 6G \
    --alignMemory 16G \
    --halAppendDisk 120G \
    --cactusOptions "--retryCount 3"
# save output to ${BASE_DIR}/hal/human-macaque-marmoset_cactus.sh
```

```bash
docker run -it --gpus all \
  --cpus 16 --memory 200g \
  -v /data/:/data \
  -v /home/kasia/cactus_tmp:/work \
  -e TMPDIR=/work \
  quay.io/comparative-genomics-toolkit/cactus:v3.0.0-gpu \
  bash ${BASE_DIR}/hal/human-macaque-marmoset_cactus.sh \
    --batchSystem singleMachine \
    --maxCores 15 \
    --defaultCores 2 \
    --defaultMemory 8G \
    --defaultDisk 50G \
    --workDir /work
```

4. Index the FASTA files using `samtools faidx`:

```bash
docker pull quay.io/biocontainers/samtools:1.22.1--h96c455f_0

for specie in calJac4 hg38 rheMac10; do
  # check if fai index exists
  if [ ! -f ${specie}.fa.fai ]; then
    echo "Indexing ${specie}.fa"
    docker run -v /data/:/data quay.io/biocontainers/samtools:1.22.1--h96c455f_0 \
      samtools faidx /data/datasets/sequence_models/genomes/fasta/${specie}.fa
  else
    echo "${specie}.fa.fai already exists, skipping indexing."
  fi
done
```

5. Create 1Mb windows for each genome:

```bash
for specie in calJac4 hg38 rheMac10; do
  echo "Creating 1Mb windows for ${specie}"
  docker run -v /data/:/data quay.io/biocontainers/bedtools:2.31.1--h13024bc_3 \
    bedtools makewindows -g /data/datasets/sequence_models/genomes/fasta/${specie}.fa.fai -w 1000000 > /data/datasets/sequence_models/genomes/windows/${specie}_1Mb_windows.bed
done
```
