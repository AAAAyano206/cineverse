"""Unaccepted 008 release, evidence binding, and fault injection without private media."""
import unittest

from check008 import BASE, background, file_hash, inspect_optics, read, structure, verify


class RoofRegression(unittest.TestCase):
    def setUp(self):
        self.data = read(BASE / 'screening.json')

    def test_scope(self):
        self.assertEqual(file_hash(BASE/'screening.json'),
                         'a5ae069319674e6d5cbb1b25f291057390bcbfb829e5d40219f1e8cae5157a5f')
        result = verify(self.data)
        self.assertFalse(result['joint_acceptance'])
        self.assertEqual(result['max_road_error_px']['revision'], .98)
        self.data['post_review_blind'] = True
        with self.assertRaisesRegex(ValueError, 'scope'):
            verify(self.data)

    def test_no_silent_substitution(self):
        self.data['attempts'][3]['reservation']['references'][1] = self.data['attempts'][4]['video']['sha256']
        with self.assertRaisesRegex(ValueError, 'detail'):
            verify(self.data)

    def test_early_damage(self):
        self.data['attempts'][4]['encoder_input_sha256'][69] = '0'*64
        with self.assertRaisesRegex(ValueError, 'treatment interval'):
            verify(self.data)

    def test_replay_is_the_first_candidate(self):
        self.data['attempts'][2]['video'] = self.data['attempts'][4]['video']
        with self.assertRaisesRegex(ValueError, 'replay'):
            verify(self.data)

    def test_hinge_and_memory(self):
        for key, value, message in [('permanent', .76, 'permanent damage'),
                                    ('smallest_link_projection_px', 0., 'joint')]:
            rows = read(BASE/'states.json')
            rows[9][key] = value
            with self.assertRaisesRegex(ValueError, message):
                structure(rows)

    def test_no_annotation_transfer(self):
        optics = read(BASE/'optics.json')
        row = optics['post_review_008R_reusing_008_anchors']['frames']['76']
        row['manual_review'] = optics['blind_pair_unblinded_A1']['frames']['76']['manual_review']
        with self.assertRaisesRegex(ValueError, 'review provenance'):
            inspect_optics(optics)

    def test_keep_failed_road_example(self):
        report = read(BASE/'road.json')
        report['revision']['64'] = read(BASE.parent/'007/road.json')['007B']['64']
        with self.assertRaisesRegex(ValueError, 'road deviation'):
            background(report)
