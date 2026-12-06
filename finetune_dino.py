import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report, f1_score)
from torch.utils.data import DataLoader
from torchvision import transforms as T
from tqdm import tqdm
from transformers import AutoModel

from dataset import IMG_SIZE, MEAN, STD, OliveLeafDataset, get_transforms

MODELS = {"small": "facebook/dinov2-small", "base": "facebook/dinov2-base"}


class DinoClassifier(nn.Module):
    def __init__(self, name, n_classes, unfreeze):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(name)
        for p in self.backbone.parameters():
            p.requires_grad = False
        if unfreeze > 0:
            for blk in self.backbone.encoder.layer[-unfreeze:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in self.backbone.layernorm.parameters():
                p.requires_grad = True
        d = self.backbone.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * d, n_classes))

    def forward(self, x):
        h = self.backbone(pixel_values=x).last_hidden_state
        return self.head(torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1))


def robust_train_transform():
    """Augmentations plus agressives : simulent une petite camera (flou, couleurs, angle)."""
    return T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.5, 1.0)),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(30),
        T.RandomPerspective(0.2, p=0.3),
        T.ColorJitter(0.4, 0.4, 0.3, 0.05),
        T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.3),
        T.ToTensor(), T.Normalize(MEAN, STD),
    ])


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu()); ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="base", choices=MODELS)
    ap.add_argument("--unfreeze", type=int, default=2, help="nombre de blocs finaux degeles")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr_backbone", type=float, default=1e-5)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--robust_aug", action="store_true")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device :", device)
    classes = json.load(open("data/classes.json"))

    tf_train = robust_train_transform() if args.robust_aug else get_transforms(True)
    dl = lambda s, tf, sh: DataLoader(OliveLeafDataset("data/splits.csv", s, tf), batch_size=args.batch_size,
                                      shuffle=sh, num_workers=args.num_workers)
    train_dl, val_dl, test_dl = (dl("train", tf_train, True), dl("val", get_transforms(False), False),
                                 dl("test", get_transforms(False), False))

    model = DinoClassifier(MODELS[args.model], len(classes), args.unfreeze).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parametres entrainables : {n_train/1e6:.2f} M")

    counts = np.bincount(train_dl.dataset.df.label_id.values, minlength=len(classes))
    weights = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)

    bb = [p for p in model.backbone.parameters() if p.requires_grad]
    groups = [{"params": model.head.parameters(), "lr": args.lr_head}]
    if bb:
        groups.append({"params": bb, "lr": args.lr_backbone})
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(train_dl))
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    Path("outputs").mkdir(exist_ok=True)
    best_f1, bad = -1.0, 0
    for ep in range(1, args.epochs + 1):
        model.train(); tot = 0.0
        for x, y in tqdm(train_dl, desc=f"Epoch {ep}/{args.epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(y)
        yv, pv = predict(model, val_dl, device)
        f1 = f1_score(yv, pv, average="macro")
        print(f"Epoch {ep:2d} | loss {tot/len(train_dl.dataset):.4f} | val F1 macro {f1:.4f}")
        if f1 > best_f1:
            best_f1, bad = f1, 0
            torch.save({"state_dict": model.state_dict(), "classes": classes, "model": args.model},
                       "outputs/finetuned.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print("Arret anticipe."); break

    # Evaluation finale UNIQUE sur le test, avec le meilleur modele (choisi sur val)
    model.load_state_dict(torch.load("outputs/finetuned.pt", map_location=device)["state_dict"])
    yt, pt = predict(model, test_dl, device)
    report = classification_report(yt, pt, target_names=classes, digits=4)
    summary = f"Fine-tuning ({args.model}, {args.unfreeze} blocs) | val F1 = {best_f1:.4f}\n\n{report}"
    print("\n" + summary)
    Path("outputs/finetune_report.txt").write_text(summary)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(yt, pt, display_labels=classes, ax=ax,
                                            xticks_rotation=20, colorbar=False)
    plt.tight_layout(); plt.savefig("outputs/finetune_confusion.png", dpi=150)


if __name__ == "__main__":
    main()
