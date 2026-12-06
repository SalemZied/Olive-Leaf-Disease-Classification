import argparse
import re
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from transformers import AutoModel

from predict import EXTS, MODELS, embed


def norm(s):
    return re.sub(r"[\s_\-]+", " ", s.strip().lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--dino", default="base", choices=MODELS)
    ap.add_argument("--clf", default="outputs/linear_probe.joblib")
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()

    bundle = joblib.load(args.clf)
    clf, classes = bundle["model"], bundle["classes"]
    cls_index = {norm(c): i for i, c in enumerate(classes)}

    items = []
    for d in sorted(Path(args.root).iterdir()):
        if not d.is_dir():
            continue
        if norm(d.name) not in cls_index:
            print(f"Dossier ignore (nom inconnu) : {d.name}  -> attendus : {classes}")
            continue
        items += [(p, cls_index[norm(d.name)]) for p in sorted(d.rglob("*")) if p.suffix.lower() in EXTS]
    if not items:
        raise SystemExit("Aucune image trouvee dans des dossiers portant un nom de classe.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dino = AutoModel.from_pretrained(MODELS[args.dino]).to(device).eval()
    if clf.n_features_in_ != 2 * dino.config.hidden_size:
        raise SystemExit("Mauvais modele DINOv2 : utilise --dino avec celui des features d'entrainement.")

    y_true, y_pred, conf = [], [], []
    for i in range(0, len(items), args.batch_size):
        chunk = items[i:i + args.batch_size]
        proba = clf.predict_proba(embed(dino, [Image.open(p).convert("RGB") for p, _ in chunk], device))
        y_true += [t for _, t in chunk]
        y_pred += proba.argmax(1).tolist()
        conf += proba.max(1).tolist()

    df = pd.DataFrame({"image": [str(p) for p, _ in items], "vrai": [classes[t] for t in y_true],
                       "predit": [classes[p] for p in y_pred], "confiance": [round(c, 3) for c in conf]})
    df["correct"] = df.vrai == df.predit
    df["incertain"] = df.confiance < args.threshold

    labels = sorted(set(y_true) | set(y_pred))
    print(f"\n{len(df)} images | accuracy = {accuracy_score(y_true, y_pred):.4f} | "
          f"F1 macro = {f1_score(y_true, y_pred, average='macro'):.4f}\n")
    print(classification_report(y_true, y_pred, labels=labels,
                                target_names=[classes[i] for i in labels], digits=3, zero_division=0))

    conf_mask = ~df.incertain
    if conf_mask.any():
        print(f"Au seuil {args.threshold} : {conf_mask.mean():.0%} des images sont tranchees, "
              f"accuracy sur celles-ci = {df[conf_mask].correct.mean():.4f}")
    print(f"Erreurs : {(~df.correct).sum()} | dont {(~df.correct & ~df.incertain).sum()} avec confiance elevee (les plus dangereuses)")
    print("\nImages mal classees :")
    print(df[~df.correct].sort_values("confiance", ascending=False)[["image", "vrai", "predit", "confiance"]]
          .to_string(index=False) or "aucune")

    Path("outputs").mkdir(exist_ok=True)
    df.to_csv("outputs/my_photos_predictions.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=labels,
                                            display_labels=[classes[i] for i in labels], ax=ax,
                                            xticks_rotation=20, colorbar=False)
    plt.tight_layout(); plt.savefig("outputs/my_photos_confusion.png", dpi=150)
    print("\nEcrit : outputs/my_photos_predictions.csv, outputs/my_photos_confusion.png")


if __name__ == "__main__":
    main()
