"""GeoTIFF and metric checks that require neither model weights nor a GPU."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin

from dataset import Scene, load_config, read_scene, scenes
from evaluate import confusion, evaluate_scene, metrics, summarize
from train import save_weights


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.before = np.broadcast_to(
            np.arange(1, 5, dtype="int16")[:, None, None] * 1000, (4, 4, 5)
        ).copy()
        self.after = self.before + 4000
        self.mask = np.zeros((4, 5), dtype="uint8")
        self.mask[1, 1] = 1

    def write(self, kind, array, nodata=None, shift=0, name="pair"):
        path = self.root / "train" / kind / (name + ".tif")
        path.parent.mkdir(parents=True, exist_ok=True)
        data = array[None] if array.ndim == 2 else array
        with rasterio.open(
            path, "w", driver="GTiff", height=data.shape[1], width=data.shape[2],
            count=len(data), dtype=data.dtype, nodata=nodata, crs="EPSG:32631",
            transform=from_origin(500000 + shift, 4500000, 10, 10),
        ) as dst:
            dst.write(data)
        return path

    def test_band_order_scale_and_validity(self):
        self.before[0, 0, 0] = self.after[3, 0, 1] = -9999
        self.mask[0, 2] = 255
        external = np.ones_like(self.mask)
        external[0, 3] = 0
        self.write("before", self.before, -9999)
        self.write("after", self.after, -9999)
        self.write("mask", self.mask, 255)
        self.write("valid", external)
        scene, = scenes(self.root, "train")
        self.assertEqual(scene.name, "pair")
        x, y, valid = read_scene(scene, 10000)
        self.assertEqual(x.shape, (8, 4, 5))
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_allclose(x[:, 1, 1], np.arange(1, 9) / 10)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(valid.dtype, np.bool_)
        expected = np.ones_like(self.mask, dtype=bool)
        expected[0, :4] = False
        np.testing.assert_array_equal(valid, expected)
        np.testing.assert_array_equal(y[valid], self.mask[valid])

    def test_unlabeled_pair_and_mismatched_filenames(self):
        self.write("before", self.before)
        self.write("after", self.after)
        scene, = scenes(self.root, "train", labeled=False)
        self.assertIsNone(read_scene(scene, 10000)[1])
        with self.assertRaises(ValueError):
            read_scene(scene, 1)
        self.write("mask", self.mask, name="other")
        with self.assertRaises((ValueError, FileNotFoundError)):
            scenes(self.root, "train")

    def test_reject_alpha_instead_of_nir(self):
        before = self.write("before", self.before)
        after = self.write("after", self.after)
        with rasterio.open(before, "r+") as src:
            ci = rasterio.enums.ColorInterp
            src.colorinterp = (ci.red, ci.green, ci.blue, ci.alpha)
        with self.assertRaisesRegex(ValueError, "alpha"):
            read_scene(Scene("rgba", before, after), 10000)

    def test_weights_only_roundtrip(self):
        path = self.root / "best.pt"
        params = {"weight": torch.ones(1)}

        class State:
            def state_dict(self):
                return params

        save_weights(State(), path)
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        torch.testing.assert_close(loaded, params)

    def test_reject_invalid_labels_and_shifted_grid(self):
        before = self.write("before", self.before)
        after = self.write("after", self.after)
        for mask, nodata in ((self.mask, 0), (self.mask * 2, None), (self.mask * 0 + 255, 255)):
            label = self.write("mask", mask, nodata)
            with self.subTest(nodata=nodata), self.assertRaises(ValueError):
                read_scene(Scene("pair", before, after, label), 10000)
        self.write("after", self.after, shift=10)
        with self.assertRaises(ValueError):
            read_scene(Scene("pair", before, after), 10000)

    def test_config_paths_and_window_limits(self):
        path = self.root / "config.yaml"

        def config(patch, stride):
            path.write_text(
                "data_root: dataset\noutput_dir: runs\n"
                f"patch_size: {patch}\nstride: {stride}\n", encoding="utf-8"
            )
            return load_config(path)

        cfg = config(64, 32)
        self.assertEqual(cfg.data_root, self.root / "dataset")
        self.assertEqual(cfg.output_dir, self.root / "runs")
        for pair in ((16, 16), (50, 32), (64, 0), (64, 65)):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                config(*pair)

    def test_masked_counts_and_undefined_scores(self):
        truth = np.array([[1, 1, 1, 0, 0, 0, 1]])
        pred = np.array([[1, 1, 0, 1, 1, 0, 0]])
        counts = confusion(truth, pred, np.array([[1, 1, 1, 1, 1, 1, 0]]))
        self.assertEqual(counts, dict(TP=2, FP=2, FN=1, TN=1))
        scores = metrics(counts)
        self.assertEqual(scores["Precision"], 50)
        self.assertAlmostEqual(scores["Recall"], 200 / 3)
        self.assertAlmostEqual(scores["F1"], 400 / 7)
        self.assertEqual(scores["IoU"], 40)
        empty = metrics(dict(TP=0, FP=0, FN=0, TN=5))
        for key in ("Precision", "Recall", "F1", "IoU"):
            self.assertIsNone(empty[key])

    def test_threshold_nodata_and_projected_area(self):
        label = self.write("mask", self.mask)
        probability = np.zeros_like(self.mask, dtype=np.float32)
        probability[1, 1] = probability[1, 2] = 0.5
        probability[0, 0] = -9999
        pred = self.write("probability", probability, -9999)
        score = evaluate_scene("one", pred, label, None, 0.5)
        self.assertEqual(score["valid_pixels"], 19)
        self.assertEqual((score["TP"], score["FP"]), (1, 1))
        self.assertEqual(score["reference_area_ha"], 0.01)
        self.assertEqual(score["predicted_area_ha"], 0.02)
        self.assertEqual(score["relative_area_bias_percent"], 100)
        other = dict(TP=3, TN=4, FP=0, FN=0)
        report = summarize([score, {**other, **metrics(other)}], 0.5)
        self.assertEqual(report["macro"]["IoU"], 75)
        self.assertEqual(report["pooled"]["IoU"], 80)
        ambiguous = self.write("probability", probability.clip(0, 1), 0, name="ambiguous")
        with self.assertRaises(ValueError):
            evaluate_scene("two", ambiguous, label, None, 0.5)
