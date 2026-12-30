import json
import unittest

from physon_audit import HERE, pack, signals, transfer, verify, verify_packed, check_initial_keys


class PhysonCompatibility(unittest.TestCase):
    def test_ambiguous_initial_state(self):
        keys = {"P0", "V0", "params_json", "node_mass", "water_surface_z0", "n_water"}
        check_initial_keys(keys)
        for changed in (keys | {"P","B"}, keys | {"B0"}, keys - {"V0"}):
            with self.assertRaises(ValueError):
                check_initial_keys(changed)

    def test_receipts(self):
        verify()
        scores = json.loads((HERE/"scores.json").read_text())
        self.assertEqual(scores["vehicle"]["roll45"]["counts"], dict(TP=3,FP=4,FN=4,TN=13))
        self.assertEqual(scores["vehicle"]["canon_crosscheck"]["changed_classes"], 0)
        self.assertEqual(scores["graph"]["wins"], 31)
        self.assertEqual(scores["graph"]["A_onroad"]["counts"], dict(TP=0,FP=1,FN=5,TN=26))

    def test_stride_cannot_supply_contact(self):
        data = transfer()
        for channel, retained in zip(("side_N", "curb_N", "roof_N"), (120, None, 348)):
            x = data["events"][channel]
            self.assertEqual(x["stride12"]["first_P"], retained)
            self.assertEqual(x["sidecar"], x["source"])
            self.assertNotEqual(x["stride12"]["peak_P"], x["source"]["peak_P"])
        self.assertEqual(data["events"]["curb_N"]["sidecar"]["positive_count"], 13)
        self.assertEqual(data["door"]["stride12"]["T20_grazing"], 0)

    def test_missing_curb_is_an_error(self):
        source = signals()
        bins = pack(source)
        del bins[15]["curb_N"]
        with self.assertRaisesRegex(ValueError, "curb_N"):
            verify_packed(bins, source)
        del source["curb_N"]
        with self.assertRaises(ValueError):
            pack(source)

    def test_zero_filled_shifted_or_truncated_load(self):
        source = signals()
        bins = pack(source)
        bins[16]["curb_N"][4][1] = 0
        with self.assertRaisesRegex(ValueError, "curb_N"):
            verify_packed(bins, source)
        bins = pack(source)
        bins[28]["roof_N"][3][0] += 1
        with self.assertRaisesRegex(ValueError, "roof_N"):
            verify_packed(bins, source)
        with self.assertRaisesRegex(ValueError, "interval"):
            verify_packed(pack(source)[:-1], source)


if __name__ == "__main__":
    unittest.main()
