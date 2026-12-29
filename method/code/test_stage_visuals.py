"""Run from method/code with python -m unittest test_stage_visuals."""

import csv
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import train_mvtec3d_jitter_class_continual as train


class StageVisualsTest(unittest.TestCase):
    @torch.no_grad()
    def test_four_stages_alignment_metrics_and_replay(self):
        size = 192
        inputs = torch.zeros(6, size, size)
        inputs[0].fill_((1 - .485) / .229)
        inputs[1].fill_(-.456 / .224)
        inputs[2].fill_(-.406 / .225)
        gt = torch.zeros(1, size, size)
        gt[:, 20:35, 30:70] = 1
        samples = [(inputs, gt * j, j, f"test/{j}/rgb/000.png", 0) for j in (0, 1)]
        scores = torch.stack([gt * 0, gt]) * 1.25 + .023

        def model(image, disable_jitter):
            return dict(en=[], de=[], class_logits=torch.zeros(len(image), 10))

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(train, "compute_pro", return_value=.6), \
                patch.object(train, "get_gaussian_kernel", return_value=torch.nn.Identity()), \
                patch.object(train, "cal_anomaly_maps", return_value=(scores, None)), \
                patch.dict(train.CLASS_TO_INDEX, {"Candy": 0}):
            args = train.build_parser().parse_args(["--output-dir", tmp, "--device", "cpu",
                                                    "--workers", "0", "--metric-size", str(size)])
            root = Path(tmp) / "visualizations"

            def run(stage):
                rows = train._evaluate(model, [samples], ["Candy"], ["Candy"], args, stage,
                                       Path(tmp), logging.getLogger("visuals"))
                return [{k: v for k, v in r.items() if k != "stage"} for r in rows]

            baseline = run(0)
            args.setting = "6-4"
            self.assertEqual(run(1), baseline)
            self.assertFalse(root.exists())
            args.setting = "6-1x4"
            for stage in (1, 2, 3, 4, 4):
                self.assertEqual(run(stage), baseline)
            self.assertEqual(len(list(root.glob("stage_*/index.csv"))), 4)
            for stage in range(1, 5):
                folder = root / f"stage_{stage}"
                with (folder / "index.csv").open(encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual([r["source"] for r in rows], [s[3] for s in samples])
                self.assertEqual(len(set(r["panel"] for r in rows)), 2)
                self.assertEqual(rows[1]["predicted_class"], "Candy")
                panel = cv2.imread(str(folder / rows[1]["panel"]))
                self.assertEqual(panel[32, 1].tolist(), [0, 0, 255])
                np.testing.assert_array_equal(panel[30:30+size, size:2*size, 0], gt[0].numpy() * 255)
                raw = cv2.imread(str(folder / rows[1]["score_map"]), cv2.IMREAD_UNCHANGED)
                self.assertEqual(raw.dtype, np.uint16)
                np.testing.assert_allclose(raw * (2 / 65535), scores[1, 0].numpy(), atol=1.6e-5)
            self.assertFalse(list(root.rglob("*.tmp")))
