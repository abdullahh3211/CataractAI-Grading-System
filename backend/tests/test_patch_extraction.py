"""Training-aligned patch grid extraction (native crop → resize per patch)."""

from __future__ import annotations

import unittest

import numpy as np

from ml_models.retinal_preprocess import extract_patches_grid, patches_to_tensor_batch


class TestPatchExtractionTrainingAligned(unittest.TestCase):
    def test_twelve_patches_row_major_shape(self) -> None:
        rng = np.random.default_rng(0)
        rgb = rng.integers(0, 255, size=(303, 407, 3), dtype=np.uint8)
        cfg = {
            "image_size": 224,
            "patch_rows": 3,
            "patch_cols": 4,
            "grayscale_to_rgb": False,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        }
        patches, boxes = extract_patches_grid(rgb, cfg)
        self.assertEqual(patches.shape, (12, 224, 224, 3))
        self.assertEqual(len(boxes), 12)

        h, w = rgb.shape[:2]
        ph, pw = h // 3, w // 4
        manual_first = rgb[0:ph, 0:pw]
        import cv2

        expected0 = cv2.resize(manual_first, (224, 224), interpolation=cv2.INTER_LINEAR)
        self.assertTrue(np.array_equal(patches[0], expected0))

        idx = 1 * 4 + 2
        manual = rgb[ph : 2 * ph, 2 * pw : 3 * pw]
        expected_mid = cv2.resize(manual, (224, 224), interpolation=cv2.INTER_LINEAR)
        self.assertTrue(np.array_equal(patches[idx], expected_mid))

    def test_tensor_batch_layout(self) -> None:
        patches = np.zeros((12, 224, 224, 3), dtype=np.uint8)
        patches[:, 10, 10, :] = 255
        cfg = {"image_size": 224, "patch_rows": 3, "patch_cols": 4, "grayscale_to_rgb": False}
        t = patches_to_tensor_batch(patches, cfg)
        self.assertEqual(tuple(t.shape), (1, 12, 3, 224, 224))


if __name__ == "__main__":
    unittest.main()
