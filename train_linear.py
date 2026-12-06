import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_model(C):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features/dinov2_base.npz")
    ap.add_argument("--classes", default="data/classes.json")
    args = ap.parse_args()

    d = np.load(args.features, allow_pickle=True)
    X, y, split, source = d["X"], d["y"], d["split"], d["source"]
    classes = json.load(open(args.classes))
    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    print(f"train {tr.sum()} | val {va.sum()} | test {te.sum()} | dim {X.shape[1]}")

    # 1. Choix de C sur la validation (jamais sur le test)
    best_C, best_f1 = None, -1
    for C in [0.001, 0.01, 0.1, 1, 10]:
        m = make_model(C).fit(X[tr], y[tr])
        f1 = f1_score(y[va], m.predict(X[va]), average="macro")
        print(f"C={C:<6} F1 macro val = {f1:.4f}")
        if f1 > best_f1:
            best_C, best_f1 = C, f1
    print("Meilleur C :", best_C)

    # 2. Modele final : train+val, evalue UNE fois sur le test
    trva = tr | va
    model = make_model(best_C).fit(X[trva], y[trva])
    pred = model.predict(X[te])
    report = classification_report(y[te], pred, target_names=classes, digits=4)
    summary = (f"Test : accuracy = {accuracy_score(y[te], pred):.4f} | "
               f"F1 macro = {f1_score(y[te], pred, average='macro'):.4f}\n\n{report}")
    print("\n" + summary)

    # 3. Generalisation entre sources : train sur A, test sur B (toutes les paires)
    #    On retire de B les images dont le groupe (quasi-doublon) existe aussi dans A :
    #    sinon la fuite entre sources gonflerait le score.
    srcs = sorted(set(source))
    extra = ""
    if len(srcs) >= 2:
        import pandas as pd
        grp = pd.read_csv("data/splits.csv").set_index("path")["group"]
        g = np.array([grp.get(p, -1) for p in d["path"]])
        for a in srcs:
            for b in srcs:
                if a == b:
                    continue
                ma, mb = (source == a), (source == b)
                if len(set(y[ma])) < len(classes) or mb.sum() == 0:
                    continue
                mb = mb & ~np.isin(g, g[ma])
                if mb.sum() == 0:
                    continue
                m = make_model(best_C).fit(X[ma], y[ma])
                f1 = f1_score(y[mb], m.predict(X[mb]), average="macro")
                line = f"Train sur '{a}' -> test sur '{b}' ({mb.sum()} images) : F1 macro = {f1:.4f}"
                print(line); extra += line + "\n"

    Path("outputs").mkdir(exist_ok=True)
    (Path("outputs") / "report.txt").write_text(summary + "\n" + extra)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y[te], pred, display_labels=classes, ax=ax,
                                            xticks_rotation=20, colorbar=False)
    plt.tight_layout(); plt.savefig("outputs/confusion_matrix.png", dpi=150)
    joblib.dump({"model": model, "classes": classes}, "outputs/linear_probe.joblib")
    print("\nEcrit : outputs/report.txt, confusion_matrix.png, linear_probe.joblib")


if __name__ == "__main__":
    main()