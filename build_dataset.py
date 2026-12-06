
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

import prepare_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="DataSet", help="dossier brut (Kaggle + GitHub...)")
    ap.add_argument("--out", default="dataset_ready", help="dossier propre a creer")
    ap.add_argument("--exclude", nargs="*", default=["archive", "_archives"],
                    help="dossiers de premier niveau a ignorer dans --root")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_hash_dist", type=int, default=10)
    ap.add_argument("--overwrite", action="store_true", help="supprime --out s'il existe deja")
    ap.add_argument("--no_validate", action="store_true")
    args = ap.parse_args()

    root, out = Path(args.root).resolve(), Path(args.out).resolve()
    if out == root or root in out.parents or out in root.parents:
        raise SystemExit("--out doit etre un dossier DIFFERENT de --root (et pas imbrique dedans). "
                         "Attention : sous Windows 'dataset' et 'DataSet' sont le meme nom.")
    if out.exists() and any(out.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"{out} existe deja et n'est pas vide. Ajoute --overwrite pour le recreer.")
        shutil.rmtree(out)

    # 1. Nettoyage + split (prepare_data ecrit data/splits.csv et data/classes.json)
    sys.argv = ["prepare_data.py", "--root", args.root, "--seed", str(args.seed),
                "--max_hash_dist", str(args.max_hash_dist), "--exclude", *args.exclude]
    prepare_data.main()

    csv = Path("data/splits.csv")
    df = pd.read_csv(csv)
    df.to_csv("data/splits_source.csv", index=False)

    # 2. Copie dans dataset_ready/<split>/<classe>/
    class_dir = {c: c.replace(" ", "_") for c in prepare_data.CLASS_NAMES}
    new_paths = []
    for i, r in enumerate(df.itertuples(index=False)):
        dst = out / r.split / class_dir[r.label] / f"{i:05d}_{Path(r.path).name}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r.path, dst)
        new_paths.append(dst.relative_to(Path.cwd()).as_posix() if Path.cwd() in dst.parents else dst.as_posix())
    manifest = df.rename(columns={"path": "source_path"}).assign(path=new_paths)
    manifest.to_csv(out / "manifest.csv", index=False)

    # 3. splits.csv pointe maintenant vers le dossier propre (meme ordre de lignes)
    df["path"] = new_paths
    df.to_csv(csv, index=False)

    print(f"\n{len(df)} images copiees dans {out}")
    print(pd.crosstab([df["split"]], df["label"], margins=True))

    # 4. Validation automatique si le validateur est present
    validator = Path("validate_dataset.py")
    if validator.exists() and not args.no_validate:
        print("\n--- Validation ---")
        sys.exit(subprocess.run([sys.executable, str(validator), "--root", str(out)]).returncode)
    print(f"\nValide avec : python validate_dataset.py --root {args.out}")


if __name__ == "__main__":
    main()
