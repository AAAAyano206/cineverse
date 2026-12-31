"""The scene preference must never substitute for a vehicle acceptance."""
import unittest
from check010 import BASE, read, verify


class PhotographyTest(unittest.TestCase):
    def setUp(self):
        self.record = read(BASE/'screening.json')

    def test_review_scope(self):
        decision = verify(self.record)
        self.assertEqual(decision['scene_preference'],'010')
        self.assertFalse(decision['vehicle_improved'])
        self.assertFalse(decision['joint_acceptance'])

    def test_false_upgrade(self):
        for key in ('vehicle_improved','joint_acceptance'):
            with self.assertRaisesRegex(ValueError,'scope'):
                verify(dict(self.record, **{key:True}))

    def test_bad_columns(self):
        self.record['columns'] = {'D8':'009C','K4':'010'}
        with self.assertRaisesRegex(ValueError,'key'):
            verify(self.record)

    def test_bad_review(self):
        self.record['documents']['sealed.md'] = 'edited'
        with self.assertRaisesRegex(ValueError,'sealed.md'):
            verify(self.record)

    def test_changed_audio(self):
        self.record['attempts'][0]['audio_packet_clock_sha256'] = 'altered'
        with self.assertRaisesRegex(ValueError,'sound'):
            verify(self.record)

    def test_modified_print(self):
        self.record['attempts'][1]['video']['sha256'] = 'modified'
        with self.assertRaisesRegex(ValueError,'replay'):
            verify(self.record)

    def test_clock(self):
        for r in self.record['attempts']:
            r['video']['frames'] = 215
        with self.assertRaisesRegex(ValueError,'clock'):
            verify(self.record)


if __name__=='__main__':
    unittest.main()
