import argparse
import json
import re
import sys
from pathlib import Path

from PIL import Image, UnidentifiedImageError

SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def normalize_name(name):
    return re.sub(r"[\s_-]+", " ", name.strip().lower())


def main():
    parser = argparse.ArgumentParser(description="Validate dataset split/class folders and images.")
    parser.add_argument("--root", default="dataset_ready",
                        help="Dataset root directory (default: dataset_ready)")
    parser.add_argument("--classes", default="data/classes.json",
                        help="JSON file containing the expected class names")
    args = parser.parse_args()

    root = Path(args.root)
    classes_path = Path(args.classes)
    errors = []

    if not root.is_dir():
        raise SystemExit(f"ERREUR: dossier dataset introuvable: {root}")
    if not classes_path.is_file():
        raise SystemExit(f"ERREUR: fichier de classes introuvable: {classes_path}")

    try:
        classes = json.loads(classes_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"ERREUR: lecture impossible de {classes_path}: {exc}")

    if not isinstance(classes, list) or len(classes) != 3 or not all(
        isinstance(name, str) and name.strip() for name in classes
    ):
        raise SystemExit(f"ERREUR: {classes_path} doit contenir exactement 3 noms de classes.")

    expected = {normalize_name(name): name for name in classes}
    if len(expected) != len(classes):
        raise SystemExit(f"ERREUR: noms de classes ambigus dans {classes_path}.")

    print(f"Dataset: {root.resolve()}")
    print(f"Classes attendues: {', '.join(classes)}")

    for split in SPLITS:
        split_dir = root / split
        if not split_dir.is_dir():
            errors.append(f"Dossier de partition manquant: {split_dir}")
            continue

        class_dirs = [entry for entry in split_dir.iterdir() if entry.is_dir()]
        actual = {}
        for class_dir in class_dirs:
            key = normalize_name(class_dir.name)
            if key not in expected:
                errors.append(f"Classe inconnue: {class_dir}")
            elif key in actual:
                errors.append(f"Deux dossiers correspondent a la meme classe: {actual[key]} et {class_dir}")
            else:
                actual[key] = class_dir

        for key, class_name in expected.items():
            class_dir = actual.get(key)
            if class_dir is None:
                errors.append(f"Classe manquante dans '{split}': {class_name}")
                continue

            images = sorted(
                path for path in class_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not images:
                errors.append(f"Aucune image dans: {class_dir}")
                print(f"  {split}/{class_name}: 0 image")
                continue

            invalid = []
            for path in images:
                try:
                    with Image.open(path) as image:
                        image.verify()
                except (OSError, UnidentifiedImageError, ValueError) as exc:
                    invalid.append((path, exc))

            print(f"  {split}/{class_name}: {len(images)} image(s), "
                  f"{len(invalid)} invalide(s)")
            for path, exc in invalid:
                errors.append(f"Image illisible: {path} ({exc})")

        loose_images = [
            path for path in split_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        for path in loose_images:
            errors.append(f"Image placee directement dans '{split}' au lieu d'un dossier de classe: {path}")

    if errors:
        print("\nVALIDATION ECHEC:")
        for error in errors:
            print(f" - {error}")
        return 1

    print("\nVALIDATION OK: les partitions train, val et test contiennent les 3 classes et des images lisibles.")
    return 0


if __name__ == "__main__":
    sys.exit(main())