"""Dataset selection, RGB-D alignment and checkpoint isolation on CPU."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image

import train_mvtec3d_jitter_class_continual as train
from training_state import check_config, training_config


class EyeCandiesTest(unittest.TestCase):
    def test_tasks_use_independent_ten_row_orders(self):
        categories = train.categories_for("eyecandies")
        self.assertEqual(categories[-4:], ["LicoriceSandwich", "Lollipop", "Marshmallow", "PeppermintCandy"])
        for protocol, sizes in (("10-0", [10]), ("9-1", [9, 1]), ("6-4", [6, 4]),
                                ("6-1x4", [6, 1, 1, 1, 1])):
            tasks = train.tasks_for(protocol, "eyecandies")
            self.assertEqual(list(map(len, tasks)), sizes)
            self.assertEqual([name for task in tasks for name in task], categories)
            self.assertEqual([train.CLASS_TO_INDEX[name] for name in categories], list(range(10)))
            tasks[0].clear()
            self.assertEqual(train.categories_for("eyecandies"), categories)
            self.assertEqual(train.tasks_for(protocol)[0], train.CATEGORIES[:sizes[0]])

    def test_legacy_and_dataset_mismatch(self):
        args = train.build_parser().parse_args(["--output-dir", "."])
        config = training_config(args)
        self.assertEqual(config.pop("dataset"), "mvtec3d")
        check_config(args, config)
        args.dataset = "eyecandies"
        with self.assertRaisesRegex(ValueError, "dataset"):
            check_config(args, config)
        check_config(args, training_config(args))
        with self.assertRaisesRegex(ValueError, "Unexpected categories"):
            train.make_sets(args, ["peach"], "train")

    def test_processed_xyz_and_chosen_classifier_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = train.build_parser().parse_args([
                "--output-dir", tmp, "--dataset", "eyecandies", "--data-path", tmp,
                "--image-size", "32", "--crop-size", "28",
            ])
            for directory in ("train/good", "test/bad", "test/good"):
                root = Path(tmp) / "LicoriceSandwich" / directory
                for field in ("rgb", "xyz", "gt"):
                    (root / field).mkdir(parents=True)
                Image.new("RGB", (32, 32), "red").save(root / "rgb/025.png")
                xyz = np.zeros((32, 32, 3), dtype=np.float64)
                xyz[4:28, 4:28, 2] = .2
                tifffile.imwrite(root / "xyz/025.tiff", xyz, photometric="rgb")
                if directory == "test/bad":
                    Image.new("RGB", (32, 32), "white").save(root / "gt/025.png")
            for phase in ("train", "test"):
                ds, = train.make_sets(args, ["LicoriceSandwich"], phase)
                self.assertEqual(len(ds), 1 if phase == "train" else 2)
                for image, mask, label, path, row in ds:
                    self.assertEqual(image.shape, (6, 28, 28))
                    self.assertTrue(torch.isfinite(image).all())
                    self.assertEqual(bool(mask.any()), bool(label))
                    self.assertEqual(row, 6)
                    self.assertEqual(Path(path).parts[-3] == "bad", bool(label))


if __name__ == "__main__":
    unittest.main()
