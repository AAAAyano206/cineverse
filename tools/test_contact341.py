"""No movies are read or generated. Exercise the collision-to-image boundary."""
import unittest
import math
from lab136 import np
import contact341 as model
from rest341 import static_patch, residuals, rests
from shutter341 import load_shell, kick, mask_of, roi, expose


class ContactTests(unittest.TestCase):
    def test_oriented_support_and_jacobian(self):
        for a,b in ((.17,-.08),(-.10,.11),(.035,.077)):
            h,J=model.support(a,b)
            normal=np.array([-math.sin(b),math.cos(b)*math.sin(a),math.cos(b)*math.cos(a)])
            np.testing.assert_allclose(h,(model.BOXES@normal).min(1))
            for j,(da,db) in enumerate(((1e-6,0.),(0.,1e-6)),1):
                numerical=(model.support(a+da,b+db)[0]-model.support(a-da,b-db)[0])/2e-6
                np.testing.assert_allclose(numerical,J[:,j],atol=1e-8)

    def test_unilateral_and_damage_memory(self):
        rows=model.solve()
        self.assertEqual([r['f'] for r in rows],list(range(69,216)))
        self.assertEqual(rows[0]['active'],0)
        self.assertTrue(0 < rows[1]['active'] < 6)
        for r in rows:
            self.assertLess(r['max_unresolved_m'],1e-9)
            self.assertGreaterEqual(min(r['impulse_Ns']),0.)
            if r['closest_m']>1e-6:self.assertEqual(r['active'],0)
        self.assertTrue(np.all(np.diff([r['plastic'] for r in rows],axis=0)>=0.))
        self.assertTrue(np.all(np.diff([r['irreversible_J'] for r in rows])>=0.))
        self.assertGreater(max(r['closest_m'] for r in rows[2:8]),.01)

    def test_fixed_print_and_separate_static_solution(self):
        # Retain the original diagnostic failure as part of the sealed record.
        # The stricter test applies to the pressure patch, not the old pixels.
        old=residuals()
        self.assertEqual(old['original_pass'],rests(old['initial_velocity'],
                                                     old['initial_weight_error_N']))
        self.assertFalse(old['alternative_used_in_film'])
        for r in model.solve()[-30:]:
            eq=static_patch(r)
            self.assertLess(np.max(np.abs(eq['velocity'])),1e-4)
            self.assertAlmostEqual(sum(eq['loads_N']),model.MASS*9.81,delta=.5)
            self.assertLess(max(abs(np.array(eq['equilibrium_error']))),1.e-5)
            self.assertTrue(np.all(np.array(eq['loads_N'])>=0))
            self.assertLess(abs(eq['pressure_offset_m']),.321)

    def test_slower_strike_crushes_less(self):
        first=model.solve()
        slow=model.solve(drop=2.3)
        self.assertLess(sum(slow[-1]['plastic']),sum(first[-1]['plastic']))
        self.assertLess(slow[-1]['irreversible_J'],first[-1]['irreversible_J'])

    def test_silhouette_guard_and_shutter_stop(self):
        field=np.full((768,1344,3),108,np.uint8)
        for f in (70,77,85,114,186):
            img=field.copy()
            load_shell(img,f)
            l,t,r,d=roi(f)
            mask=mask_of(f,l,t,r,d,1.)
            # The wet contact shadow can fall on asphalt. No shift of
            # background markings beyond its support or in the upper sky.
            self.assertTrue(np.all(img[:t]==field[:t]))
            self.assertTrue(np.all(img[t:t+30,l:r][mask[:30]<.01]==108))
            self.assertFalse(np.array_equal(img,field))
        self.assertGreater(np.linalg.norm(kick(71)),0.)
        for f in (41,186,215):
            np.testing.assert_array_equal(kick(f),[0.,0.])
            result,span=expose(field,img,field,f)
            self.assertTrue(np.array_equal(result,img))
            self.assertEqual(max(span),0.)


if __name__=='__main__':unittest.main()
