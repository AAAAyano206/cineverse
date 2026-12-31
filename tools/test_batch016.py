"""Controls for the frozen evidence. Requires no scan, GPU or video installation."""
import unittest

from check016 import ROOT, audit_rows, classify, verify
from trial012 import read


def metrics(n):
    return read(ROOT/f'{n:03}/metrics.json')


class BatchEvidence(unittest.TestCase):
    def test_public_package(self):
        report=verify()
        self.assertEqual(report['numeric'],[True,True,False,True,True])
        self.assertEqual(report['attempts'],11)
        self.assertFalse(report['film_accepted'])

    def test_review_embeds_verified_stages(self):
        from review016 import render
        self.assertEqual(render(),(ROOT/'016/review.html').read_text())

    def test_axle_swap_must_fail(self):
        d=metrics(12)
        d['error_px']['swap'][1]=2
        self.assertFalse(classify(12,d))

    def test_no_uninformative_ground_comparison(self):
        d=metrics(13)
        d['side'][1]['before']['spill']=0.
        self.assertFalse(classify(13,d))

    def test_wheel_erasure_rejected(self):
        d=metrics(15)
        d['main'][3]['opaque'][1]=2
        self.assertFalse(classify(15,d))

    def test_six_individual_gates(self):
        d=metrics(16)
        r=next(r for r in d['views'] if r['camera']=='C' and r['deg']==300)
        r['coverage'][1]=dict(marked=90,roi=100,fraction=.90)
        self.assertFalse(classify(16,d))

    def test_missing_camera(self):
        d=metrics(16)
        d['views'].pop()
        with self.assertRaisesRegex(ValueError,'held-out'):
            classify(16,d)

    def test_replay_must_match(self):
        runs=read(ROOT/'016/runs.json')
        runs[1]['artifacts']['roll.mp4']='0'*64
        with self.assertRaisesRegex(ValueError,'replay'):
            audit_rows(16,runs)

    def test_seam_or_protected_surface_regression(self):
        d=metrics(16)
        d['closure_max_abs'][1]=1
        self.assertFalse(classify(16,d))
        d=metrics(16)
        d['views'][0]['protected_mae']=2.01
        self.assertFalse(classify(16,d))
