import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from fit_anomaly import knn_score
from train_linear import make_model

SPLITS = ("train", "val", "test")


def embed_folders(data_dir, dino, batch_size, num_workers):
    """Embeddings [CLS | moyenne des patchs] de toutes les images de train/val/test."""
    import torch
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder
    from tqdm import tqdm
    from transformers import AutoModel

    from dataset import get_transforms
    from predict import MODELS

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device :", device, "| modele :", MODELS[dino])
    model = AutoModel.from_pretrained(MODELS[dino]).to(device).eval()
    tf = get_transforms(train=False)

    classes, Xs, ys, splits, paths = None, [], [], [], []
    for split in SPLITS:
        ds = ImageFolder(Path(data_dir) / split, transform=tf)
        if classes is None:
            classes = ds.classes
        elif ds.classes != classes:
            raise SystemExit(f"Classes differentes dans '{split}' : {ds.classes} vs {classes}")
        dl = DataLoader(ds, batch_size=batch_size, num_workers=num_workers)
        with torch.no_grad():
            for x, y in tqdm(dl, desc=f"Embeddings {split}"):
                h = model(pixel_values=x.to(device)).last_hidden_state
                Xs.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1).cpu().numpy())
                ys.append(y.numpy())
        splits += [split] * len(ds)
        paths += [p for p, _ in ds.samples]
    return (np.concatenate(Xs).astype(np.float32), np.concatenate(ys), np.array(splits),
            np.array(paths), classes)


def fit_and_evaluate(X, y, split, classes, out_dir, k=5, percentile=95.0, meta=None):
    out_dir = Path(out_dir)
    tr, va, te = split == "train", split == "val", split == "test"
    print(f"train {tr.sum()} | val {va.sum()} | test {te.sum()} | dim {X.shape[1]}")

    # Classifieur : C choisi sur val
    best_C, best_f1 = None, -1.0
    for C in [0.001, 0.01, 0.1, 1, 10]:
        f1 = f1_score(y[va], make_model(C).fit(X[tr], y[tr]).predict(X[va]), average="macro")
        print(f"C={C:<6} F1 macro val = {f1:.4f}")
        if f1 > best_f1:
            best_C, best_f1 = C, f1
    model = make_model(best_C).fit(X[tr | va], y[tr | va])

    # Evaluation test (une seule fois)
    pred = model.predict(X[te])
    acc, f1m = accuracy_score(y[te], pred), f1_score(y[te], pred, average="macro")
    summary = (f"Test : accuracy = {acc:.4f} | F1 macro = {f1m:.4f} | C = {best_C}\n\n"
               + classification_report(y[te], pred, target_names=classes, digits=4))
    print("\n" + summary)

    # Detecteur d'anomalies : index sur train, seuil sur val
    nn = NearestNeighbors(metric="cosine", algorithm="brute").fit(normalize(X[tr]))
    thr = float(np.percentile(knn_score(nn, X[va], k), percentile))
    flag_test = float((knn_score(nn, X[te], k) > thr).mean())
    line = (f"Anomalies : seuil = {thr:.4f} (percentile {percentile} de val) | "
            f"images de test connues signalees a tort : {flag_test:.1%}")
    print(line)

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "classes": classes}, out_dir / "classifier.joblib")
    joblib.dump({"nn": nn, "k": k, "threshold": thr, "percentile": percentile}, out_dir / "anomaly.joblib")
    (out_dir / "report.txt").write_text(summary + "\n" + line + "\n")
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y[te], pred, display_labels=classes, ax=ax,
                                            xticks_rotation=20, colorbar=False)
    plt.tight_layout(); plt.savefig(out_dir / "confusion_matrix.png", dpi=150); plt.close(fig)
    info = {"created": datetime.now().isoformat(timespec="seconds"), "classes": classes,
            "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
            "C": best_C, "val_f1_macro": best_f1, "test_accuracy": acc, "test_f1_macro": f1m,
            "anomaly_k": k, "anomaly_threshold": thr, "anomaly_percentile": percentile,
            "test_false_anomaly_rate": flag_test, **(meta or {})}
    (out_dir / "meta.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_ready")
    ap.add_argument("--dino", default="base", choices=["small", "base", "large"])
    ap.add_argument("--name", default=None, help="nom du modele (defaut : dinov2_<dino>_v2)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--percentile", type=float, default=95.0)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--reuse", action="store_true", help="reutiliser features.npz s'il existe")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    name = args.name or f"dinov2_{args.dino}_v2"
    out_dir = Path("models") / name
    feats = out_dir / "features.npz"
    if (out_dir / "classifier.joblib").exists() and not args.overwrite:
        raise SystemExit(f"{out_dir} existe deja : choisis un autre --name, ou ajoute --overwrite.")

    if args.reuse and feats.exists():
        d = np.load(feats, allow_pickle=True)
        X, y, split, paths = d["X"], d["y"], d["split"], d["path"]
        classes = json.loads(str(d["classes"]))
        print("Embeddings recharges :", feats)
    else:
        X, y, split, paths, classes = embed_folders(args.data, args.dino, args.batch_size, args.num_workers)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(feats, X=X, y=y, split=split, path=paths, classes=json.dumps(classes))

    info = fit_and_evaluate(X, y, split, classes, out_dir, args.k, args.percentile,
                            meta={"dino": args.dino, "data": args.data})
    print(f"\nModele ecrit dans {out_dir}\\ :")
    print("  python predict.py photo.jpg --dino", args.dino,
          f"--clf {out_dir}/classifier.joblib --anomaly {out_dir}/anomaly.joblib")


if __name__ == "__main__":
    main()