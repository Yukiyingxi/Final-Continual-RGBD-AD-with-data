"""Evaluation-only RGB-D panels. Decode a score PNG as pixels * 2 / 65535."""

import csv
from pathlib import Path

import cv2
import numpy as np

from training_state import atomic_file


def _png(path, pixels):
    ok, data = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise OSError(f"Could not encode {path}")
    with atomic_file(path) as f:
        f.write(data.tobytes())


def _panel(bgr, mask, scores, low, high, caption):
    height, width = mask.shape
    # One display scale for all normal and defective samples of this class.
    values = np.clip((scores - low) / max(high - low, 1e-8), 0, 1)
    heat = cv2.applyColorMap(np.rint(values * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    gt = cv2.cvtColor(mask * 255, cv2.COLOR_GRAY2BGR)
    overlay = cv2.addWeighted(bgr, .48, heat, .52, 0)
    canvas = np.full((height + 62, width * 4, 3), 24, dtype=np.uint8)
    canvas[30:30+height] = np.concatenate([bgr, gt, heat, overlay], axis=1)
    if width < 180:
        return canvas[30:30+height]

    def text(label, x, y):
        cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .46,
                    (235, 235, 235), 1, cv2.LINE_AA)

    for i, name in enumerate(("RGB", "Ground truth", "Anomaly score", "Overlay")):
        text(name, i * width + 8, 20)
    text(caption, 8, height + 51)
    bar = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    canvas[height+40:height+52, 3*width-80:4*width-80] = cv2.applyColorMap(bar, cv2.COLORMAP_INFERNO)
    text(f"{low:.4f}", 3 * width - 142, height + 51)
    text(f"{high:.4f}", 4 * width - 70, height + 51)
    return canvas


class StageVisuals:
    def __init__(self, output_dir, stage):
        self.stage = stage
        self.root = Path(output_dir) / "visualizations" / f"stage_{stage}"
        self.rows = []
        self.samples = []

    def collect(self, inputs, paths, predictions, size):
        # Save only uint8 previews of the current class, never GPU tensors.
        rgb = inputs[:, :3].permute(0, 2, 3, 1).numpy()
        rgb = rgb * np.float32([.229, .224, .225]) + np.float32([.485, .456, .406])
        for image, path, pred in zip(rgb, paths, predictions):
            bgr = np.rint(np.clip(image[:, :, ::-1], 0, 1) * 255).astype(np.uint8)
            preview = cv2.resize(bgr, (size[1], size[0]), interpolation=cv2.INTER_AREA)
            self.samples.append((preview, str(path), pred))

    def save_class(self, category, masks, scores, labels, image_scores):
        if not (len(self.samples) == len(masks) == len(scores) == len(labels) == len(image_scores)):
            raise RuntimeError("Visualizations do not match evaluation samples")
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite anomaly maps for {category}")
        folder = self.root / category
        folder.mkdir(parents=True, exist_ok=True)
        low, high = np.percentile(scores, [1, 99.95])
        for i, (preview, path, pred) in enumerate(self.samples):
            # Stable dataset indices also disambiguate repeated names like good/000 and cut/000.
            panel = folder / f"{i:05d}.png"
            score = folder / f"{i:05d}_score.png"
            caption = (f"Stage {self.stage}   {category}   #{i:05d}   "
                       f"{'defect' if labels[i] else 'normal'}   score {image_scores[i]:.5f}")
            _png(panel, _panel(preview, masks[i], scores[i], low, high, caption))
            # Cosine distance has a fixed [0, 2] range across all stages.
            _png(score, np.rint(np.clip(scores[i], 0, 2) * (65535 / 2)).astype(np.uint16))
            self.rows.append(dict(stage=self.stage, category=category, source=path,
                                  label=int(labels[i]), predicted_class=pred,
                                  image_score=float(image_scores[i]), display_low=low, display_high=high,
                                  panel=panel.relative_to(self.root).as_posix(),
                                  score_map=score.relative_to(self.root).as_posix()))
        self.samples.clear()

    def finish(self):
        # Replaying an interrupted stage replaces its files and index, never appends rows.
        with atomic_file(self.root / "index.csv", mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
