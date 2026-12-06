import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

IMG_SIZE = 224  # multiple de 14 (patch DINOv2)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # normalisation ImageNet


def get_transforms(train: bool):
    if train:
        return T.Compose([
            T.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(20),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ])
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(IMG_SIZE),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


class OliveLeafDataset(Dataset):
    def __init__(self, csv_path="data/splits.csv", split="train", transform=None):
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.transform = transform or get_transforms(train=(split == "train"))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row["path"]).convert("RGB")
        return self.transform(img), int(row["label_id"])


def get_loaders(csv_path="data/splits.csv", batch_size=32, num_workers=2):
    return {
        s: DataLoader(OliveLeafDataset(csv_path, s), batch_size=batch_size,
                      shuffle=(s == "train"), num_workers=num_workers)
        for s in ("train", "val", "test")
    }


if __name__ == "__main__":
    import json
    import matplotlib.pyplot as plt

    classes = json.load(open("data/classes.json"))
    loaders = get_loaders(num_workers=0)
    for s, dl in loaders.items():
        print(s, len(dl.dataset), "images")

    x, y = next(iter(loaders["train"]))
    print("Batch :", x.shape, y[:8].tolist())

    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, img, lab in zip(axes.flat, x[:8], y[:8]):
        ax.imshow((img * std + mean).clamp(0, 1).permute(1, 2, 0))
        ax.set_title(classes[lab]); ax.axis("off")
    plt.tight_layout(); plt.savefig("data/preview.png"); print("Apercu : data/preview.png")
