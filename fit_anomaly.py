import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


def knn_score(nn, X, k):
    """Distance cosinus moyenne aux k plus proches voisins d'entrainement."""
    dist, _ = nn.kneighbors(normalize(X), n_neighbors=k)
    return dist.mean(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features/dinov2_base.npz")
    ap.add_argument("--classes", default="data/classes.json")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--percentile", type=float, default=95.0)
    ap.add_argument("--out", default="outputs/anomaly.joblib")
    args = ap.parse_args()

    d = np.load(args.features, allow_pickle=True)
    X, y, split = d["X"], d["y"], d["split"]
    classes = json.load(open(args.classes))
    tr, va, te = split == "train", split == "val", split == "test"

    nn = NearestNeighbors(metric="cosine", algorithm="brute").fit(normalize(X[tr]))
    s_val, s_test = knn_score(nn, X[va], args.k), knn_score(nn, X[te], args.k)
    thr = float(np.percentile(s_val, args.percentile))

    print(f"Distance kNN (k={args.k}) sur images connues :")
    print(f"  val  : mediane {np.median(s_val):.4f} | p95 {np.percentile(s_val, 95):.4f} | max {s_val.max():.4f}")
    print(f"  test : mediane {np.median(s_test):.4f} | p95 {np.percentile(s_test, 95):.4f} | max {s_test.max():.4f}")
    print(f"Seuil d'anomalie = {thr:.4f} (percentile {args.percentile} de la validation)")
    print(f"Images de TEST connues signalees a tort comme anomalies : {(s_test > thr).mean():.1%} "
          f"(attendu ~{100 - args.percentile:.0f}%)")
    for i, c in enumerate(classes):
        m = y[te] == i
        print(f"   {c:<20} {(s_test[m] > thr).mean():.1%}")

    Path(args.out).parent.mkdir(exist_ok=True)
    joblib.dump({"nn": nn, "k": args.k, "threshold": thr, "percentile": args.percentile}, args.out)
    print("Ecrit :", args.out)


if __name__ == "__main__":
    main()
