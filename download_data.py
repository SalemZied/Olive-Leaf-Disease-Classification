import argparse
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

GITHUB_ZIP = "https://github.com/sinanuguz/CNN_olive_dataset/archive/refs/heads/master.zip"
KAGGLE_ID = "habibulbasher01644/olive-leaf-image-dataset"


def download_kaggle(dst: Path):
    import kagglehub
    src = Path(kagglehub.dataset_download(KAGGLE_ID))
    print("Kaggle telecharge dans le cache :", src)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    print("Copie vers :", dst)


def find_extractor():
    candidates = [
        ("7z", lambda a, o: ["7z", "x", "-y", f"-o{o}", str(a)]),
        ("7za", lambda a, o: ["7za", "x", "-y", f"-o{o}", str(a)]),
        ("7zz", lambda a, o: ["7zz", "x", "-y", f"-o{o}", str(a)]),
        ("unrar", lambda a, o: ["unrar", "x", "-o+", str(a), str(o) + "/"]),
        ("unar", lambda a, o: ["unar", "-f", "-o", str(o), str(a)]),
        ("bsdtar", lambda a, o: ["bsdtar", "-xf", str(a), "-C", str(o)]),
    ]
    for name, cmd in candidates:
        if shutil.which(name):
            return cmd
    # Windows : emplacements habituels
    for p in (r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"):
        if Path(p).exists():
            return lambda a, o, p=p: [p, "x", "-y", f"-o{o}", str(a)]
    return None


def download_github(root: Path):
    arch_dir, out_dir = root / "_archives", root / "github"
    arch_dir.mkdir(parents=True, exist_ok=True)
    zpath = arch_dir / "_repo.zip"
    print("Telechargement GitHub (peut etre volumineux)...")
    urllib.request.urlretrieve(GITHUB_ZIP, zpath)
    with zipfile.ZipFile(zpath) as z:
        for m in z.namelist():
            if m.lower().endswith(".rar"):
                target = arch_dir / Path(m).name
                with z.open(m) as fi, open(target, "wb") as fo:
                    shutil.copyfileobj(fi, fo)
    zpath.unlink()

    rars = sorted(arch_dir.glob("*.rar"))
    print("Archives :", [r.name for r in rars])
    extractor = find_extractor()
    if extractor is None:
        print("\n!! Aucun outil d'extraction RAR trouve (7-Zip, unrar, unar, bsdtar).")
        print(f"   Installe 7-Zip, ou extrais a la main chaque archive de {arch_dir}")
        print(f"   dans {out_dir}/<nom_archive>/ puis lance prepare_data.py.")
        return
    for r in rars:
        o = out_dir / r.stem
        o.mkdir(parents=True, exist_ok=True)
        print("Extraction", r.name, "->", o)
        subprocess.run(extractor(r, o), check=True, stdout=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset")
    ap.add_argument("--skip_kaggle", action="store_true")
    ap.add_argument("--skip_github", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    root.mkdir(exist_ok=True)
    if not args.skip_kaggle:
        download_kaggle(root / "kaggle")
    if not args.skip_github:
        download_github(root)
    print("\nTermine. Contenu de", root, ":")
    for p in sorted(root.iterdir()):
        print(" -", p.name)


if __name__ == "__main__":
    main()
