"""Check the motion law and measured release. No extra renders in the test suite."""
import hashlib
import json
import unittest
import wave
from pathlib import Path

import numpy as np

import foley340 as f


MEASUREMENTS = Path(__file__).resolve().parents[1] / "research/340/foley/measurements.json"


class Foley340(unittest.TestCase):
    def test_motion_and_sample_clock(self):
        self.assertEqual(f.RATE // f.FPS, 2000)
        self.assertEqual((f.N, f.STOP), (216000, 168000))
        speed, travel = f.motion()
        np.testing.assert_allclose(speed[:f.STOP:2000], 14 - np.arange(84) / 6)
        np.testing.assert_allclose(np.diff(travel) * f.RATE, (speed[1:] + speed[:-1]) / 2,
                                   atol=1e-8, rtol=0)
        self.assertTrue(np.all(speed[f.STOP:] == 0))
        self.assertTrue(np.all(travel[f.STOP:] == 24.5))

    def test_measured_stop_and_level(self):
        data = json.loads(MEASUREMENTS.read_text())
        self.assertEqual(data["post_stop_moving_peak"], 0)
        self.assertLessEqual(data["pcm_peak_dbfs"], -2)
        blocks = data["rms_dbfs_every_half_second"]
        self.assertEqual(len(blocks), 9)
        self.assertGreater(blocks[0] - blocks[-1], 16)
        self.assertGreater(blocks[-1], -50)
        self.assertLess(abs(blocks[-2] - blocks[-1]), 3)

    @unittest.skipUnless(f.DEFAULT.exists(), "render the optional local WAV first")
    def test_rendered_pcm(self):
        data = json.loads(MEASUREMENTS.read_text())
        self.assertEqual(hashlib.sha256(f.DEFAULT.read_bytes()).hexdigest(), data["wav_sha256"])
        with wave.open(str(f.DEFAULT), "rb") as wav:
            self.assertEqual(wav.getparams()[:5], (2, 2, 48000, 216000, "NONE"))
            x = np.frombuffer(wav.readframes(f.N), dtype="<i2").reshape(f.N, 2).astype(float) / 32768
        self.assertFalse(np.any(x[[0, -1]]))
        self.assertLess(np.max(np.abs(x)), 10**(-2 / 20))
        self.assertFalse(np.array_equal(x[:, 0], x[:, 1]))
        self.assertEqual([f.rms_dbfs(block) for block in np.split(x, 9)],
                         data["rms_dbfs_every_half_second"])
        self.assertGreater(f.rms_dbfs(x[:2000]), -24)
        self.assertLess(f.rms_dbfs(x[-500:]), -55)


if __name__ == "__main__":
    unittest.main()
