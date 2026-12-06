import argparse
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features/dinov2_base.npz")
    ap.add_argument("--model", default="outputs/linear_probe.joblib")
    ap.add_argument("--classes", default="data/classes.json")
    ap.add_argument("--max_show", type=int, default=12)
    args = ap.parse_args()

    d = np.load(args.features, allow_pickle=True)
    classes = json.load(open(args.classes))
    te = d["split"] == "test"
    X, y, src, path = d["X"][te], d["y"][te], d["source"][te], d["path"][te]

    model = joblib.load(args.model)["model"]
    proba = model.predict_proba(X)
    pred = proba.argmax(1)
    conf = proba.max(1)

    df = pd.DataFrame({"path": path, "source": src, "true": [classes[i] for i in y],
                       "pred": [classes[i] for i in pred], "confidence": conf.round(3),
                       "error": pred != y})
    print("Erreurs :", int(df.error.sum()), "/", len(df))
    print("\nTaux d'erreur par source :")
    print(df.groupby("source")["error"].agg(["sum", "count", "mean"]).round(4))
    print("\nTaux d'erreur par classe vraie :")
    print(df.groupby("true")["error"].agg(["sum", "count", "mean"]).round(4))
    print(f"\nConfiance moyenne : correctes = {df[~df.error].confidence.mean():.3f} | "
          f"erreurs = {df[df.error].confidence.mean():.3f}")

    err = df[df.error].sort_values("confidence", ascending=False)
    err.to_csv("outputs/errors.csv", index=False)
    show = err.head(args.max_show)
    if len(show):
        cols = min(4, len(show)); rows = int(np.ceil(len(show) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.2 * rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, (_, r) in zip(axes.flat, show.iterrows()):
            ax.imshow(Image.open(r.path).convert("RGB"))
            ax.set_title(f"vrai : {r.true}\nprédit : {r.pred} ({r.confidence:.2f})", fontsize=9)
        plt.tight_layout(); plt.savefig("outputs/errors_grid.png", dpi=130)
        print("\nEcrit : outputs/errors.csv, outputs/errors_grid.png")
    else:
        print("Aucune erreur a afficher.")


if __name__ == "__main__":
    main()
