"""Offline checks for the reference data, saved models and inference code."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

import calories
import classify
from image_data import CLASSES, COUNTS, ROOT, split


class ProjectTests(unittest.TestCase):
    def test_encoded_rows(self):
        x, y, raw = calories.dataset()
        self.assertEqual(x.shape, (455, 29))
        self.assertEqual(len(y), 455)
        self.assertEqual(raw.category.nunique(), 16)
        pd.testing.assert_frame_equal(calories.encode_input(raw), x, check_dtype=False)

    def test_split_integrity(self):
        for legacy in (False, True):
            parts = calories.split_rows(455, legacy)
            self.assertEqual([len(v) for v in parts.values()], [318, 68, 69])
            self.assertEqual(
                sorted(np.concatenate(list(parts.values()))), list(range(455))
            )

    def test_saved_regressors_match_every_test_prediction(self):
        x, y, _ = calories.dataset()
        frame = pd.read_csv(ROOT / "results/test_predictions.csv")
        metrics = pd.read_csv(ROOT / "results/regression.csv")
        for key in calories.MODELS:
            with self.subTest(model=key):
                data = frame[frame.model == key]
                idx = calories.split_rows(len(y), key == "gradient-boosting")["test"]
                np.testing.assert_array_equal(idx, data.row)
                np.testing.assert_array_equal(y.iloc[idx], data.actual)
                pred = calories.predict(calories.load_bundled(key), x.iloc[idx])
                np.testing.assert_allclose(pred, data.predicted, rtol=1e-6, atol=1e-5)
                ref = metrics[(metrics.model == key) & (metrics.split == "test")].iloc[
                    0
                ]
                for name, value in calories.score(y.iloc[idx], pred).items():
                    self.assertAlmostEqual(value, ref[name], places=4)

    def test_invalid_inputs(self):
        df = pd.read_csv(ROOT / "data/example.csv")
        for invalid in [
            df.assign(category="unknown"),
            df.assign(protein=-1),
            df.drop(columns="fiber"),
            df.assign(sodium=np.nan),
            df.iloc[:0],
        ]:
            with self.assertRaises(ValueError):
                calories.encode_input(invalid)

    def test_checksums(self):
        root = ROOT / "models"
        for name, digest in json.loads((root / "checksums.json").read_text()).items():
            self.assertEqual(
                hashlib.sha256((root / name).read_bytes()).hexdigest(), digest
            )

    def test_baseline_inference(self):
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), color=(40, 120, 80)).save(buf, format="PNG")
        buf.seek(0)
        scores = classify.classify(buf, key="naive-bayes")
        self.assertEqual(len(scores), 17)
        self.assertTrue(np.isfinite(scores).all())
        self.assertAlmostEqual(scores.sum(), 1)

    def test_class_order_and_partition(self):
        self.assertEqual(sorted(COUNTS), CLASSES)
        self.assertEqual(sum(COUNTS.values()), 14541)
        files = [f"{c}/{i}.jpg" for c in CLASSES for i in range(10)]
        self.assertEqual(split(files), split(list(reversed(files))))
        for part in split(files):
            self.assertEqual({Path(f).parent.name for f in part}, set(CLASSES))

    def test_release_manifest(self):
        self.assertEqual(len(classify.INDEX), 4)
        files = set()
        for pair in classify.INDEX.values():
            self.assertEqual(set(pair), {"final", "best"})
            for info in pair.values():
                self.assertRegex(info["sha256"], r"^[a-f0-9]{64}$")
                self.assertTrue(info["file"].endswith(".keras"))
                files.add(info["file"])
        self.assertEqual(len(files), 8)

    def test_download_is_verified_before_cache(self):
        payload = b"offline fixture"
        info = dict(
            file="mock.keras",
            bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(classify.INDEX, {"mock": {"final": info}}),
        ):
            folder = Path(tmp)
            with patch.object(classify, "urlopen", return_value=io.BytesIO(b"broken")):
                with self.assertRaises(ValueError):
                    classify.checkpoint("mock", "final", folder)
            self.assertFalse(list(folder.iterdir()))
            with patch.object(
                classify, "urlopen", return_value=io.BytesIO(payload)
            ) as fetch:
                for _ in range(2):
                    file = classify.checkpoint("mock", "final", folder)
                    self.assertEqual(file.read_bytes(), payload)
                fetch.assert_called_once()
                file.write_bytes(b"corrupted")
                with self.assertRaises(ValueError):
                    classify.checkpoint("mock", "final", folder)


if __name__ == "__main__":
    unittest.main()
