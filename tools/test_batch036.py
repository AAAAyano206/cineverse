"""Counterexamples for the public claims. The scan and rendering libraries are optional."""
import unittest
from check036 import ROOT, read, classify, verify
from review036 import render
from motion029 import solve


def get(n):
    return read(ROOT/f'{n:03}/metrics.json')


class FilmTests(unittest.TestCase):
    def test_rejections_preserved(self):
        report=verify()
        self.assertEqual(report['numeric_failures'],[18,20,25,30])
        self.assertFalse(report['joint_acceptance'])

    def test_unseen_view_cannot_disappear(self):
        d=get(27)
        d['rows'].pop(3)
        with self.assertRaisesRegex(ValueError,'holdout'):
            classify(27,d)

    def test_visibility_is_not_an_average(self):
        d=get(27)
        d['rows'][2]['floor'][1]['marked']=0
        self.assertFalse(classify(27,d))

    def test_wheel_openings(self):
        d=get(22)
        a,b=d['rows'][0]['wheel']
        d['rows'][0]['wheel']=[a,a]
        self.assertFalse(classify(22,d))

    def test_bad_cycle(self):
        d=get(28)
        d['seam'][0]=1
        self.assertFalse(classify(28,d))

    def test_no_excitation(self):
        t=solve(trip=False)
        self.assertIsNone(t['events']['roof_impact'])
        self.assertLess(max(abs(x['roll']) for x in t['frames']),.002)
        self.assertEqual(max(q['crush'] for q in t['frames']),0)

    def test_default_event_times_and_identity(self):
        t=solve()
        reference=read(ROOT/'029/trajectory.json')
        self.assertEqual(len(t['frames']),168)
        for k in ['trip','side_contact','roof_impact','stop']:
            self.assertAlmostEqual(t['events'][k],reference['events'][k],places=6)
        for j,r in enumerate(t['frames']):
            self.assertAlmostEqual(j/24,r['t'],places=7)
            self.assertAlmostEqual(r['x'],reference['frames'][j]['x'],places=6)
        self.assertLess(t['events']['roof_impact'],t['events']['crush_start'])

    def test_control_no_permanent_damage(self):
        t=solve(crush=False)
        self.assertEqual(max(x['crush'] for x in t['frames']),0.)
        self.assertGreater(max(x['roof_flex'] for x in t['frames']),.001)

    def test_park_drift(self):
        d=get(36)
        d['drift']=.04
        self.assertFalse(classify(36,d))

    def test_false_sparks(self):
        d=get(35)
        d['control']=1
        self.assertFalse(classify(35,d))

    def test_audio_clock(self):
        d=get(36)
        d['sound']['triggers_s']['roof_impact']+=.05
        self.assertFalse(classify(36,d))

    def test_embedded_viewer(self):
        self.assertEqual(render(),(ROOT/'036/review.html').read_text())
