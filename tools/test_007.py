"""007 public receipt checks and fault injection. No private pixels required."""
import unittest

from check007 import BASE, file_hash, read, verify


class ScreeningRegression(unittest.TestCase):
    def setUp(self):
        self.evidence = read(BASE / 'screening.json')

    def test_evidence_and_negative_result(self):
        self.assertEqual(file_hash(BASE / 'screening.json'),
                         'c74362dcff4a31efd5c9c41c7ab8ae51b31f0c17300350b2dd7cbcf58df3db04')
        self.assertEqual(verify(self.evidence), dict(unique_frames=96, first_spark=71,
                         peak_spark_area=74, joint_acceptance=False))
        self.evidence['joint_acceptance'] = True
        with self.assertRaisesRegex(ValueError, 'scope'):
            verify(self.evidence)

    def test_locked_column_order(self):
        self.evidence['columns'] = {'S3': '007B', 'K8': '006'}
        with self.assertRaisesRegex(ValueError, 'blind key'):
            verify(self.evidence)

    def test_airborne_spark(self):
        self.evidence['frames'][57]['spark_pixels_over_24'] = 1
        with self.assertRaisesRegex(ValueError, 'spark timing'):
            verify(self.evidence)

    def test_recovering_plastic_fold(self):
        row = self.evidence['frames'][78]
        row['permanent'] -= .1
        row['elastic'] += .1
        with self.assertRaisesRegex(ValueError, 'permanent'):
            verify(self.evidence)

    def test_folded_map(self):
        self.evidence['frames'][62]['min_det'] = -.01
        with self.assertRaisesRegex(ValueError, 'sampling'):
            verify(self.evidence)

    def test_replay_and_budget(self):
        self.evidence['attempts'][-1]['sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'replay'):
            verify(self.evidence)
        del self.evidence['attempts'][0]
        with self.assertRaisesRegex(ValueError, 'budget'):
            verify(self.evidence)

    def test_known_paint_regression(self):
        self.assertEqual(file_hash(BASE / 'road.json'),
                         'e067726508f938e83c9065946e3182649b91efa321d8aac92db5baedf0f9c82f')
        data = read(BASE / 'road.json')
        self.assertEqual(len(data['006']), 17)
        self.assertLess(abs(data['006']['64']['residual_px']), 1.)
        self.assertLess(data['007B']['64']['residual_px'], -6.)


if __name__ == '__main__':
    unittest.main()
