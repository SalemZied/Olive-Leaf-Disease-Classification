import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoModel

from dataset import get_transforms
from fit_anomaly import knn_score

MODELS = {"small": "facebook/dinov2-small", "base": "facebook/dinov2-base",
          "large": "facebook/dinov2-large"}
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


@torch.no_grad()
def embed(model, imgs, device):
    tf = get_transforms(train=False)                      # meme preprocessing que l'extraction
    x = torch.stack([tf(im) for im in imgs]).to(device)
    h = model(pixel_values=x).last_hidden_state
    return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="image ou dossier")
    ap.add_argument("--dino", default="base", choices=MODELS)
    ap.add_argument("--clf", default="outputs/linear_probe.joblib")
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--anomaly", default="outputs/anomaly.joblib")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    src = Path(args.input)
    paths = sorted(p for p in src.rglob("*") if p.suffix.lower() in EXTS) if src.is_dir() else [src]
    if not paths:
        raise SystemExit("Aucune image trouvee.")

    bundle = joblib.load(args.clf)
    clf, classes = bundle["model"], bundle["classes"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dino = AutoModel.from_pretrained(MODELS[args.dino]).to(device).eval()
    if clf.n_features_in_ != 2 * dino.config.hidden_size:
        raise SystemExit(f"Le classifieur attend {clf.n_features_in_} valeurs mais DINOv2-{args.dino} en donne "
                         f"{2 * dino.config.hidden_size} : utilise --dino avec le modele des features d'entrainement.")

    anom = joblib.load(args.anomaly) if Path(args.anomaly).exists() else None
    if anom is None:
        print("(pas de detecteur d'anomalies : lance fit_anomaly.py pour l'activer)\n")

    rows = []
    for i in range(0, len(paths), args.batch_size):
        chunk = paths[i:i + args.batch_size]
        imgs = [Image.open(p).convert("RGB") for p in chunk]
        emb = embed(dino, imgs, device)
        proba = clf.predict_proba(emb)
        dist = knn_score(anom["nn"], emb, anom["k"]) if anom else [float("nan")] * len(chunk)
        for p, pr, dd in zip(chunk, proba, dist):
            k = int(pr.argmax())
            if anom and dd > anom["threshold"]:
                verdict = "ANOMALIE"
            else:
                verdict = "OK" if pr[k] >= args.threshold else "INCERTAIN"
            rows.append({"image": p.name, "classe": classes[k], "confiance": round(float(pr[k]), 3),
                         "distance": round(float(dd), 4), "verdict": verdict,
                         **{f"p_{c}": round(float(v), 3) for c, v in zip(classes, pr)}})

    df = pd.DataFrame(rows)
    cols = ["image", "classe", "confiance"] + (["distance"] if anom else []) + ["verdict"]
    print(df[cols].to_string(index=False))
    if anom:
        print(f"\nSeuil d'anomalie : distance > {anom['threshold']:.4f}")
    print(f"{(df.verdict == 'ANOMALIE').sum()} anomalie(s), {(df.verdict == 'INCERTAIN').sum()} incertaine(s), "
          f"{(df.verdict == 'OK').sum()} OK sur {len(df)} image(s)")
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.csv, index=False)
        print("Ecrit :", args.csv)


if __name__ == "__main__":
    main()
