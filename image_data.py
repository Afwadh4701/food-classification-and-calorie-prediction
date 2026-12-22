"""Image file discovery, the training split and the portable Naive Bayes baseline."""

import argparse
import json
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

ROOT = Path(__file__).resolve().parent
COUNTS = json.loads((ROOT / "data/image_classes.json").read_text())
CLASSES = sorted(COUNTS)
EXT = {".jpg", ".jpeg", ".png", ".gif", ".bmp"}


def split(paths):
    """Keep a stable order across filesystems. The original notebook used os.listdir."""
    ordered = sorted(
        paths, key=lambda f: (Path(f).parent.name, Path(f).name.casefold(), str(f))
    )
    categories = [Path(p).parent.name for p in ordered]
    if set(categories) != set(CLASSES):
        raise ValueError("Use the 17 class directories in data/image_classes.json.")
    train, hold = train_test_split(
        ordered, stratify=categories, test_size=0.3, random_state=42
    )
    val, test = train_test_split(
        hold,
        stratify=[Path(f).parent.name for f in hold],
        test_size=0.5,
        random_state=42,
    )
    return train, val, test


def folders(root):
    """Skip unsupported files and keep the originals untouched."""
    root = Path(root).expanduser()
    missing = [c for c in CLASSES if not (root / c).is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing class folders under {root}: {missing}")
    files = []
    for c in CLASSES:
        for p in (root / c).iterdir():
            if not p.is_file() or p.suffix.lower() not in EXT:
                continue
            try:
                with Image.open(p) as image:
                    image.verify()
            except (OSError, SyntaxError, ValueError) as exc:
                raise ValueError(f"Unreadable image {p}") from exc
            files.append(str(p.resolve()))
    return split(files)


def pixels(file):
    with Image.open(file) as im:
        return np.asarray(im.convert("RGB").resize((32, 32))).reshape(-1)


def fit_baseline(archive, out):
    """Read a local collection ZIP directly. It needs one directory per class."""
    with zipfile.ZipFile(archive) as z:
        names = [
            n
            for n in z.namelist()
            if Path(n).suffix.lower() in EXT and not n.startswith("__MACOSX/")
        ]
        train, valid, test = split(names)

        def read(paths):
            x = np.stack([pixels(BytesIO(z.read(p))) for p in paths])
            y = [CLASSES.index(Path(p).parent.name) for p in paths]
            return x, np.array(y)

        X, y = read(train)
        clf = GaussianNB().fit(X, y)
        print(f"Rows: {len(train)} train, {len(valid)} validation, {len(test)} test")
        for name, files in (("validation", valid), ("test", test)):
            print(f"{name} accuracy: {clf.score(*read(files)):.4%}")
        out.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(
            out,
            means=clf.theta_,
            variances=clf.var_,
            priors=clf.class_prior_,
            classes=np.asarray(CLASSES),
        )
        print(f"Saved {out.name}")


def predict_baseline(file, checkpoint):
    """Use the fitted class means, variances and priors without unpickling objects."""
    with np.load(checkpoint, allow_pickle=False) as data:
        if data["classes"].tolist() != CLASSES:
            raise ValueError("Unexpected class order")
        x, mu, var = pixels(file), data["means"], data["variances"]
        logp = np.log(data["priors"]) - 0.5 * (
            np.log(2 * np.pi * var) + (x - mu) ** 2 / var
        ).sum(axis=1)
        rel = np.exp(logp - logp.max())
        return rel / rel.sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fit the image baseline on a local ZIP"
    )
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/gaussian-nb.npz")
    args = parser.parse_args()
    fit_baseline(args.archive, args.output)
