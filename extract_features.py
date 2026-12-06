
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel

from dataset import get_transforms

MODELS = {
    "small": "facebook/dinov2-small",   # 384 dim  - rapide
    "base": "facebook/dinov2-base",     # 768 dim  - bon compromis
    "large": "facebook/dinov2-large",   # 1024 dim - plus lourd
}


class ImgDS(Dataset):
    def __init__(self, df, tf):
        self.df, self.tf = df.reset_index(drop=True), tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        return self.tf(Image.open(self.df.path[i]).convert("RGB")), i


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="base", choices=MODELS)
    ap.add_argument("--csv", default="data/splits.csv")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=2)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device :", device, "| modele :", MODELS[args.model])
    model = AutoModel.from_pretrained(MODELS[args.model]).to(device).eval()

    df = pd.read_csv(args.csv)
    dl = DataLoader(ImgDS(df, get_transforms(train=False)), batch_size=args.batch_size,
                    num_workers=args.num_workers)

    feats = np.zeros((len(df), model.config.hidden_size * 2), dtype=np.float32)
    for x, idx in tqdm(dl, desc="Embeddings"):
        out = model(pixel_values=x.to(device)).last_hidden_state   # (B, 1+N, D)
        cls, patch_mean = out[:, 0], out[:, 1:].mean(dim=1)
        feats[idx.numpy()] = torch.cat([cls, patch_mean], dim=1).cpu().numpy()

    Path("features").mkdir(exist_ok=True)
    out_path = Path("features") / f"dinov2_{args.model}.npz"
    np.savez_compressed(out_path, X=feats, y=df.label_id.values, split=df.split.values,
                        source=df.source.values, path=df.path.values)
    print("Ecrit :", out_path, feats.shape)


if __name__ == "__main__":
    main()
