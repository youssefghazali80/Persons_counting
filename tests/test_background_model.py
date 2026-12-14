import unittest
import numpy as np
from background_model import create_model


class BackgroundChecks(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((2, 3, 3), 100, dtype=np.uint8)
        self.model = create_model(self.frame, 0.01)

    def test_same_frame_is_background(self):
        mask = self.model.updateParam(self.frame, np.ones((2, 3)))
        np.testing.assert_array_equal(mask, np.zeros((2, 3), dtype=np.uint8))
        self.assertEqual(mask.dtype, np.uint8)

    def test_changed_pixel_is_foreground(self):
        frame = self.frame.copy()
        frame[0, 0] = 250
        mask = self.model.updateParam(frame, np.ones((2, 3)))
        self.assertEqual(mask[0, 0], 255)
        self.assertEqual(mask[1, 1], 0)
        np.testing.assert_allclose(self.model.omegas.sum(axis=2), 1.0)
        self.assertTrue(np.isfinite(self.model.sigmaSQs).all())

    def test_invalid_frame(self):
        with self.assertRaises(ValueError):
            create_model(np.zeros((2, 3)), 0.01)


if __name__ == "__main__":
    unittest.main()
