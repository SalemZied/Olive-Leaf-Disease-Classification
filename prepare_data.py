import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# Les 3 classes = noms des dossiers (apres normalisation : minuscules, _ et - -> espace).
# Les images qui ne sont pas dans un dossier portant l'un de ces noms sont IGNOREES (et listees).
CLASS_NAMES = ["aculus olearius", "healthy", "olive peacock spot"]


def get_label(p: Path, root: Path) -> str:
    """Classe = nom du dossier qui contient l'image (ex. .../Healthy/img1.jpg -> 'healthy').
    Casse, tirets et underscores sont normalises pour que les 2 sources donnent le meme nom."""
    return re.sub(r"[\s_\-]+", " ", p.parent.name.strip().lower())


def get_source(p: Path, root: Path) -> str:
    rel = p.relative_to(root).parts
    return rel[0] if len(rel) > 1 else "root"


def dhash(im: Image.Image, size: int = 16) -> np.ndarray:
    """Hash perceptuel (difference hash) : vecteur binaire de size*size bits."""
    g = np.asarray(im.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten().astype(np.uint8)


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def build_groups(hashes, max_dist=4):
    """Regroupe les quasi-doublons (phash proche) pour qu'ils restent dans le meme split."""
    n = len(hashes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    arr = np.stack(hashes)
    for i in tqdm(range(n), desc="Quasi-doublons"):
        d = (arr[i + 1:] != arr[i]).sum(axis=1)
        for j in np.where(d <= max_dist)[0]:
            a, b = find(i), find(i + 1 + j)
            if a != b:
                parent[a] = b
    return [find(i) for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset")
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="dossiers de premier niveau a ignorer (ex. --exclude archive)")
    ap.add_argument("--classes", nargs="*", default=CLASS_NAMES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_hash_dist", type=int, default=10,
                    help="distance de Hamming max (sur 256 bits) pour regrouper deux images ; 0 = identiques seulement")
    args = ap.parse_args()

    root = Path(args.root)
    assert root.exists(), f"Dossier introuvable : {root} (lance d'abord download_data.py)"

    # 1. Inventaire
    rows, skipped = [], []
    for p in root.rglob("*"):
        if p.suffix.lower() not in EXTS:
            continue
        src = get_source(p, root)
        if src in args.exclude:
            continue
        lab = get_label(p, root)
        if lab in args.classes:
            rows.append({"path": p.as_posix(), "label": lab, "source": src})
        else:
            skipped.append(p.parent.relative_to(root).as_posix())
    df = pd.DataFrame(rows)
    if skipped:
        print(f"ATTENTION : {len(skipped)} images ignorees (dossier != {args.classes}) :")
        for f, n in pd.Series(skipped).value_counts().head(10).items():
            print(f"   {n:5d}  {f}")
    if df.empty:
        raise SystemExit("Aucune image trouvee : verifie le contenu du dossier.")
    print(f"{len(df)} images retenues")
    print(pd.crosstab(df["label"], df["source"], margins=True), "\n")
    if df["label"].nunique() != len(args.classes):
        raise SystemExit("Une classe est absente du dataset (voir tableau ci-dessus).")

    # 2. Images corrompues + phash
    ok, hashes = [], []
    for p in tqdm(df["path"], desc="Lecture images"):
        try:
            with Image.open(p) as im:
                hashes.append(dhash(im))
            ok.append(True)
        except Exception:
            ok.append(False)
    print("Corrompues supprimees :", len(ok) - sum(ok))
    df = df[ok].reset_index(drop=True)

    # 3. Doublons exacts (y compris ENTRE sources)
    df["md5"] = [md5(Path(p)) for p in df["path"]]
    nl = df.groupby("md5")["label"].nunique()
    conflict = set(nl[nl > 1].index)
    if conflict:
        print("Groupes a labels contradictoires supprimes :", len(conflict))
    dup = df.duplicated("md5", keep="first")
    cross = df[df.duplicated("md5", keep=False)].groupby("md5")["source"].nunique().gt(1).sum()
    print("Doublons exacts supprimes :", int(dup.sum()), f"(dont {cross} groupes presents dans plusieurs sources)")
    keep = ~df["md5"].isin(conflict) & ~dup
    hashes = [h for h, k in zip(hashes, keep) if k]
    df = df[keep].reset_index(drop=True)

    # 4. Quasi-doublons -> groupes
    df["group"] = build_groups(hashes, args.max_hash_dist)
    sizes = df.groupby("group").size()
    print("Groupes :", len(sizes), "pour", len(df), "images ; plus gros groupe :", int(sizes.max()))

    # 5. Split stratifie par groupe ~70/15/15
    classes = sorted(df["label"].unique())
    df["label_id"] = df["label"].map({c: i for i, c in enumerate(classes)})
    sg = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=args.seed)
    tv_idx, te_idx = next(sg.split(df, df["label_id"], df["group"]))
    tv = df.iloc[tv_idx]
    sg2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=args.seed)
    tr_rel, va_rel = next(sg2.split(tv, tv["label_id"], tv["group"]))
    df["split"] = ""
    df.loc[tv.index[tr_rel], "split"] = "train"
    df.loc[tv.index[va_rel], "split"] = "val"
    df.loc[df.index[te_idx], "split"] = "test"

    # 6. Verifications
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not (set(df[df.split == a].group) & set(df[df.split == b].group)), f"Fuite {a}/{b}"
    print("\nRepartition par classe :")
    print(pd.crosstab(df["split"], df["label"], margins=True))
    print("\nRepartition par source :")
    print(pd.crosstab(df["split"], df["source"], margins=True))

    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    df[["path", "label", "label_id", "source", "group", "split"]].to_csv(out / "splits.csv", index=False)
    (out / "classes.json").write_text(json.dumps(classes, indent=2))
    print(f"\nEcrit : {out/'splits.csv'} et {out/'classes.json'}")


if __name__ == "__main__":
    main()