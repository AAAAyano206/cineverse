"""Failure controls for the public nine-second study."""
import unittest

from check009 import BASE, measure, read, verify


class Rainline009(unittest.TestCase):
    def setUp(self):
        self.data = read(BASE/'screening.json')
        self.report = read(BASE/'motion.json')

    def test_measured_rest_without_joint_acceptance(self):
        result = verify(self.data)
        self.assertFalse(result['joint_acceptance'])
        self.assertEqual(result['rest_seconds'], 1.25)
        self.assertEqual(result['rest_worst_px'], .089)

    def test_intermediate_slide_and_return(self):
        self.report['stop']['tracks']['car'][0]['frame_centers'][12][0] += 3
        with self.assertRaisesRegex(ValueError, 'stop drift'):
            measure(self.report)

    def test_absent_road_patch(self):
        self.report['stop']['tracks']['road'][1]['tracked_reliably'] = False
        with self.assertRaisesRegex(ValueError, 'feature track'):
            measure(self.report)

    def test_missing_displacement(self):
        self.report['motion']['frames'][43]['relative'] = None
        with self.assertRaisesRegex(ValueError, 'coverage'):
            measure(self.report)

    def test_backwards_motion(self):
        self.report['motion']['frames'][18]['relative'] = [-6, 0]
        with self.assertRaisesRegex(ValueError, 'reversal'):
            measure(self.report)

    def test_duplicate_or_failed_print(self):
        self.data['attempts'][2]['video']['unique_decoded_frames'] = 215
        with self.assertRaisesRegex(ValueError, 'clock'):
            verify(self.data)
        self.data['attempts'].pop(1)
        with self.assertRaisesRegex(ValueError, 'budget'):
            verify(self.data)

    def test_blind_record_and_promotion(self):
        self.data['documents']['sealed.md'] = 'modified'
        with self.assertRaisesRegex(ValueError, 'sealed.md'):
            verify(self.data)
        self.data['joint_acceptance'] = True
        with self.assertRaisesRegex(ValueError, 'scope'):
            verify(self.data)


if __name__ == '__main__':
    unittest.main()
