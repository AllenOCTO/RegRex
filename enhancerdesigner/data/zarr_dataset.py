import pandas as pd, torch, zarr
from torch.utils.data import Dataset


class ZarrSingleSpecies(Dataset):
    def __init__(self, zarr_root: str, species: str, target_length: int):
        self.root = zarr.open_group(zarr_root, mode="r")
        self.g = self.root[species]
        self.T = target_length

    def __len__(self):
        return self.g["seq"].shape[0]

    def __getitem__(self, i):
        seq = torch.as_tensor(self.g["seq"][i], dtype=torch.long)
        tgt = torch.as_tensor(self.g["target"][i], dtype=torch.float32)
        msk = torch.as_tensor(self.g["mask"][i], dtype=torch.float32)
        if tgt.shape[0] != self.T:
            diff = tgt.shape[0] - self.T
            s = diff // 2
            e = s + self.T
            tgt = tgt[s:e]
            msk = msk[s:e]
        return {"seq": {"single": seq}, "target": {"single": tgt}, "mask": {"single": msk}}
