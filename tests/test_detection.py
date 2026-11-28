"""The gallery detector is unchanged and still hits the committed fixtures."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from digikala_code_finder import (  # noqa: E402
    CODE_SIZE_MAX,
    CODE_SIZE_MIN,
    DARK_FRAC_MIN,
    RED_FRAC_MIN,
    ground_truth_from_name,
    is_code_image,
    is_ignored_size,
)
from code_readers import CODE_RE  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class DetectionTests(unittest.TestCase):
    def test_thresholds_are_the_ones_tuned_on_the_full_sample_set(self):
        self.assertEqual(RED_FRAC_MIN, 0.08)
        self.assertEqual(DARK_FRAC_MIN, 0.20)
        self.assertEqual(CODE_SIZE_MIN, 400)
        self.assertEqual(CODE_SIZE_MAX, 700)

    def test_banners_and_blank_squares_are_not_code_images(self):
        banner = Image.new("RGB", (1200, 171), (180, 0, 0))
        promo = Image.new("RGB", (1024, 1024), (180, 0, 0))
        blank = Image.new("RGB", (480, 480), (255, 255, 255))
        self.assertTrue(is_ignored_size(1200, 171))
        self.assertTrue(is_ignored_size(1024, 1024))
        self.assertFalse(is_code_image(banner)[0])
        self.assertFalse(is_code_image(promo)[0])
        self.assertFalse(is_code_image(blank)[0])

    def test_fixtures_are_labeled_code_images(self):
        paths = sorted(
            p for p in FIXTURES.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        self.assertGreaterEqual(len(paths), 10)
        self.assertLessEqual(len(paths), 12)
        for path in paths:
            truth = ground_truth_from_name(path)
            self.assertIsNotNone(truth, path.name)
            self.assertRegex(truth, CODE_RE)
            image = Image.open(path).convert("RGB")
            self.assertEqual(image.size, (480, 480), path.name)
            hit, red_frac, dark_frac = is_code_image(image)
            self.assertTrue(
                hit,
                f"{path.name} was not detected (red={red_frac:.3f}, dark={dark_frac:.3f})",
            )


if __name__ == "__main__":
    unittest.main()
