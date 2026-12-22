"""Predict a food category from a local image using a Group 6 checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from PIL import Image

from image_data import CLASSES, ROOT, predict_baseline

RELEASE = "https://github.com/Afwadh4701/food-classification-and-calorie-prediction/releases/download/v1.0.0"
INDEX = json.loads((ROOT / "models/vision.json").read_text())


def verify(path, record):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != record["sha256"] or path.stat().st_size != record["bytes"]:
        raise ValueError(
            f"Integrity check failed for {path.name}. Download a fresh copy from the release."
        )


def checkpoint(key, variant, folder):
    """Cache a single release asset after checking it against the repository manifest."""
    record = INDEX[key][variant]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / record["file"]
    if path.exists():
        verify(path, record)
        return path
    url = RELEASE + "/" + path.name
    print(f"Downloading {path.name} ({record['bytes'] / 1e6:.1f} MB)")
    with NamedTemporaryFile(dir=folder, delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        try:
            with urlopen(url, timeout=90) as response, staging.open("wb") as dest:
                while block := response.read(1024 * 1024):
                    dest.write(block)
                    if dest.tell() > record["bytes"]:
                        raise ValueError("Download exceeded the expected file size.")
        except OSError as exc:
            raise RuntimeError(
                f"Download {url} manually and save it as {path}."
            ) from exc
        verify(staging, record)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
    return path


def classify(image, key="efficientnetb0", variant="final", folder=ROOT / "models"):
    if key == "naive-bayes":
        if variant != "final":
            raise ValueError("Naive Bayes has only one checkpoint.")
        return predict_baseline(image, folder / "gaussian-nb.npz")

    from tensorflow import keras

    with Image.open(image) as src:
        picture = src.convert("RGB").resize((256, 256), Image.Resampling.NEAREST)
        batch = np.array(picture, dtype=np.float32)[None, ...]
    # Match the original generator, including any further processing in the saved graph.
    if key == "cnn":
        batch /= 255.0
    elif key == "densenet121":
        batch = keras.applications.densenet.preprocess_input(batch)
    elif key == "resnet50":
        batch = keras.applications.resnet.preprocess_input(batch)
    elif key == "efficientnetb0":
        batch = keras.applications.efficientnet.preprocess_input(batch)
    else:
        raise ValueError(f"Unknown model {key}")
    path = checkpoint(key, variant, folder)
    model = keras.models.load_model(path, compile=False, safe_mode=True)
    scores = model(batch, training=False).numpy()[0]
    if (
        scores.shape != (len(CLASSES),)
        or not np.isfinite(scores).all()
        or not np.isclose(scores.sum(), 1.0, atol=1e-4)
    ):
        raise ValueError("Invalid model output")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--model", choices=[*INDEX, "naive-bayes"], default="efficientnetb0"
    )
    parser.add_argument("--checkpoint", choices=["best", "final"], default="final")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument(
        "--top", type=int, choices=range(1, len(CLASSES) + 1), default=3
    )
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error("Supply a path to a local image.")
    if args.model == "naive-bayes" and args.checkpoint == "best":
        parser.error("Naive Bayes has only one checkpoint.")
    scores = classify(args.image, args.model, args.checkpoint, args.model_dir)
    for idx in np.argsort(-scores)[: args.top]:
        print(f"{CLASSES[idx]:<24} {scores[idx]:.2%}")


if __name__ == "__main__":
    main()
