import pandas as pd
import zarr

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)


zarr_base_path = "/scratch1/basal_ganglia/dataset.zarr"
tables_base_path = "/scratch1/basal_ganglia/tables"

# Open zarr
root = zarr.open(zarr_base_path, mode="r")

# List species
logger.info("Species:", list(root.group_keys()))

# Check one species
human = root["Homo_sapiens"]
logger.info(f"Human arrays: {list(human.array_keys())}")
logger.info(f"  seq: {human['seq'].shape}, {human['seq'].dtype}")
logger.info(f"  target: {human['target'].shape}")
logger.info(f"  mask: {human['mask'].shape}")
if "similarity" in human:
    logger.info(f"  similarity: {human['similarity'].shape}")
    logger.info(f"  targets: {human['similarity'].attrs.get('target_species')}")

# Load coords table
coords = pd.read_parquet(f"{tables_base_path}/Homo_sapiens_coords.parquet")
logger.info("\nCoords sample:")
logger.info(coords.head(3))

# Check one sequence
i = 2
logger.info("First sequence:")
logger.info(f"  ID: {coords.iloc[i]['id']}")
logger.info(f"  seq: {''.join('ACGTN'[x] for x in human['seq'][i, :1500])}")
logger.info(f"  target sum: {human['target'][i].sum()}")
if "similarity" in human:
    logger.info(f"  similarity: {human['similarity'][i][0]} & {human['similarity'][i][1]}")
