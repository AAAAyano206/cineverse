"""Regression and failure injection with no restricted media or local solver needed."""
import csv
import unittest
from judge006 import BASE, CASES, controls, evaluate, old, read, report


class LayerRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = (BASE/"samples.csv").read_bytes()
        cls.receipts = read(BASE/"runs.json")
        cls.result = report(cls.data,cls.receipts)
        cls.check = read(BASE/"verification.json")
        cls.baseline, _ = controls()

    def test_pinned_evidence(self):
        for name,checksum in {
            "protocol.md":"096b2c373994e1ab2f9c16d84ede1aed22924d38182970b0dc038a05303ffb83",
            "runs.json":"d325a01a11d48e21d61974e8df2cc9ac3bdcc0ba5fbeba1b9b59b57dfeb28210",
            "sealed.md":"c14c9d6d112cb2bb3e33c42df8cb32399eaea8cdf567bf3eaa1f95d90610cf2f",
            "blind.json":"2aa677ce127ca3aaa7362f0ef2d1189dd418be8bd7a72a71f02d65d7c16fe642",
            "screening.json":"72fa2baede6ca9bbcf5ea40e019a563dea73102398eff9e1669902e51267fdf9",
            "verification.json":"f416d8de4eb119067f14906cf712c2d41ecd65fe1eb613ac4d60b82e9128901a"
        }.items():
            self.assertEqual(old.sha((BASE/name).read_bytes()),checksum,name)
        self.assertEqual(self.result,read(BASE/"results.json"))
        with self.assertRaisesRegex(ValueError,"altered table"):
            report(self.data.replace(b"C4800",b"S4800",1),self.receipts)

    def test_independent_evidence(self):
        for name in CASES:
            a = self.result[name]
            b = self.check["candidates"][name]
            self.assertFalse(b["telemetry_errors"])
            self.assertEqual(a["vetoes"],b["failed_checks"])
            self.assertEqual(a["vetoes"],["peak","slide"])
            for key,other in (("peak_s","peak_step_s"),("min_end_mm","step_outer_min_mm"),
                              ("stable_m","stable_slide_m"),("travel_from_340_m","P340_slide_m"),
                              ("peak_stored_J","layer_peak_J"),("layer_work_J","layer_net_work_J"),
                              ("max_inner_change_m","inner_update_m"),("backing_steps","layer_downward_steps")):
                self.assertAlmostEqual(a[key],b[other],places=8)
            self.assertAlmostEqual(a["peak_kN"]*1000,b["peak_N"])
            self.assertEqual(b["q_rebound"]["peak_end_window_P"]+1,self.receipts["details"][name]["max_elastic_P"])
            self.assertEqual(b["first_events_P"],[109,182,339])
            self.assertEqual(len(self.receipts["details"][name]["sites"]),16)
        self.assertTrue(self.check["repeat_bytes"])
        self.assertEqual(self.receipts["attempts"][0]["motion"],self.receipts["attempts"][2]["motion"])

    def test_loss_of_support_is_distinct_from_tilt_and_travel(self):
        for name,v in self.result.items():
            ref = self.baseline["S"+name[1:]]
            self.assertEqual(v["zero_load_after_340"],[[355,370]])
            self.assertEqual(v["low_angle_after_340"],[[353,449]])
            self.assertEqual((v["first_full_suffix"],v["stable_suffix"]),(371,449))
            self.assertLess(abs(v["travel_from_340_m"]-ref["travel_from_340_m"]),.003)
            self.assertLess(v["stable_delta_m"],-17.6)
            self.assertGreater(v["peak_ratio"],1.15)
            self.assertLess(v["peak_kN"], self.baseline["I"+name[1:]]["peak_kN"])
            self.assertGreater(v["impulse_339_351_Ns"],self.baseline["I"+name[1:]]["impulse_339_351_Ns"])

    def test_fail_closed_on_layer_errors(self):
        with (BASE/"samples.csv").open() as f:
            rows = [{k:v if k=="case" else float(v) for k,v in row.items()}
                    for row in csv.DictReader(f) if row["case"]=="C4800"]
        detail = self.receipts["details"]["C4800"]
        for field,value,gate in (("infeasible",1,"inner_solve"),("inner_change_m",1e-11,"inner_solve"),
                                 ("constitutive_error_m",2e-6,"contact_law"),("loaded_gap_m",2e-6,"contact_law"),
                                 ("bottom_min_mm",-.00101,"backing"),("layer_max_mm",32.1,"travel_limit")):
            with self.subTest(field=field):
                fake = list(rows)
                fake[342] = {**fake[342],field:value}
                d = dict(detail)
                if field=="bottom_min_mm":
                    fake[342]["bottom_below"] = 1
                if field=="layer_max_mm":
                    d["max_e_mm"] = value
                self.assertIn(gate,evaluate("C4800",fake,d,self.baseline["S4800"])["vetoes"])

    def test_screening_has_separate_picture_and_clock(self):
        s = read(BASE/"screening.json")
        self.assertFalse(s["solver_driven"])
        self.assertEqual(s["source_sha256"],read(BASE.parent/"001/media.json")["pairs"]["full"]["normal"]["sha256"])
        for name in ("sealed.md","blind.json"):
            self.assertEqual(s[name.split(".")[0]+"_sha256"],old.sha((BASE/name).read_bytes()))
        self.assertEqual(s["picture_sha256"],read(BASE/"blind.json")["picture_sha256"])
        self.assertEqual(s["final"]["unique_decoded_frames"],96)
        self.assertTrue(s["final"]["pts_zero_based_uniform"] and s["mux_preserves_video"])
        self.assertEqual(s["grade_check"]["matching_luma_argmax"],96)
        self.assertEqual(s["sound_check"]["peak_correlation_lag_samples"],0)
        self.assertEqual(s["sound_check"]["decoded_samples_per_channel"],4*s["audio_hz"])
        self.assertEqual(s["final"]["video_rate"],"24")
        self.assertEqual(s["final"]["duration_seconds"],"4")
        self.assertFalse(any(BASE.glob("*.mp4")))


if __name__=="__main__":
    unittest.main()
