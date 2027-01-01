import unittest

from stage137 import car_mask, cv2, mask_change, match, np, obstacle, texture


class StageControls(unittest.TestCase):
    def test_template_shift_and_cropped_search(self):
        canvas = np.zeros((100, 100), np.float32)
        rng = np.random.default_rng(137)
        canvas[35:66, 35:66] = rng.uniform(0, 255, (31, 31))
        shifted = cv2.warpAffine(canvas, np.float32([[1, 0, 4], [0, 1, -7]]), (100, 100))
        fit = match(canvas, shifted, (50, 50), half=10, radius=12)
        self.assertTrue(fit['usable'])
        self.assertEqual(fit['xy'], (54, 43))
        fit = match(canvas, shifted, (50, 50), half=10, radius=7)
        self.assertFalse(fit['usable'])

    def test_translation_does_not_create_shape_change(self):
        a = np.zeros((768, 1344, 3), np.uint8)
        a[265:318, 660:736] = [130, 70, 63]
        b = np.roll(a, 21, axis=1)
        b = np.roll(b, 7, axis=0)
        self.assertAlmostEqual(mask_change(car_mask(a), car_mask(b)), 0)

    def test_bright_thin_line_vs_block(self):
        bgr = np.zeros((768, 1344, 3), np.uint8)
        xy = (800, 510)
        bgr[544:545, 790:813] = 160
        luminance = bgr[..., 0].astype(np.float32)
        self.assertIsNone(obstacle(bgr, luminance, xy, 40))
        bgr[544:551, 790:813] = 160
        luminance = bgr[..., 0].astype(np.float32)
        candidate = obstacle(bgr, luminance, xy, 40)
        self.assertGreaterEqual(candidate['area_px'], 60)
        self.assertLessEqual(candidate['radial_gap_px'], 14)

    def test_texture_zero_under_constant_brightness_change(self):
        for level in (20, 40, 80):
            self.assertAlmostEqual(texture(np.full((21, 21), level, np.float32))['relative_fine_rms'], 0, places=5)


if __name__ == '__main__':
    unittest.main()
