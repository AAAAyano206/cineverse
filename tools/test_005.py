"""Public regression, no native solver or restricted inputs required."""
import csv
import json
from pathlib import Path
import unittest

from judge005 import BASE, LIMIT, PRIMARY, judge, report, sha, summarize


def read(name):
    return json.loads((BASE/name).read_bytes())


def rows(tag):
    with (BASE/"samples.csv").open() as stream:
        return [{k:v if k=="case" else float(v) for k,v in r.items()}
                for r in csv.DictReader(stream) if r["case"]==tag]


class ContactRegression(unittest.TestCase):
    def test_frozen_material(self):
        for name,checksum in {
            "protocol.md":"a698495f4fcfa39ed58cb4c1d6d13daa0679c77124bded18d9dbca5e4d355b6c",
            "driver.json":"ec83642e881de89b25b24c248b6577e0aea5ff404e2d08e95b35a0c6e24557b8",
            "runs.json":"b3f9f4ea1d4cc50756be538ba7edc45ba37479fb2203c6d363e704dcb111ab5c",
            "sealed.md":"4550b9f6ec01ed1067ad8c55be4f94829e6867121ce3eeee8294e2f5caacb7d0",
            "blind.json":"1c7d95352bb7c65d11a250df8984c446d2017f54ddaa0f56d58579494fbd2e32",
            "key.json":"5839364e17e3b002e0ba2d2cf5b4b6793984d7e76e09c615e0d28ad389325f4d",
            "receipt.json":"0b57cf908bb9aae5e6eb15862b347f2260cfa98ca9159b920c37f4088cf11b05",
        }.items():
            self.assertEqual(sha((BASE/name).read_bytes()),checksum,name)
        key=read("key.json")
        self.assertEqual(key["blind_sha256"],read("blind.json"))
        self.assertEqual(set(key["methods"].values()),set("SHI"))
        self.assertEqual(sorted(key["source_P"].values()),[338,339,340,343,351,369,479])

    def test_verdict_and_frequency(self):
        table=(BASE/"samples.csv").read_bytes()
        rec=read("runs.json")
        results=report(table,rec)
        self.assertEqual(results,read("results.json"))
        with self.assertRaisesRegex(ValueError,"altered"):
            report(table.replace(b"S4800",b"I4800",1),rec)
        for hz in ("4800","9600"):
            s,h,i=[results[m+hz] for m in "SHI"]
            self.assertEqual(s["vetoes"],["clearance"])
            self.assertEqual(h["vetoes"],["clearance","peak","slide"])
            self.assertEqual(i["vetoes"],["peak","slide"])
            self.assertEqual(i["tilt_below_175_after_full"],[[354,386]])
            self.assertEqual((i["first_full_suffix"],i["stable_suffix"]),(340,386))
            self.assertGreater(i["peak_kN"]/s["peak_kN"],1.5)
            self.assertLess(abs(i["travel_from_340_m"]-s["travel_from_340_m"]),.002)
            self.assertGreater(s["stable_m"]-i["stable_m"],7.57)
            self.assertGreaterEqual(i["min_end_mm"],LIMIT)
            self.assertGreaterEqual(i["min_frame_mm"],LIMIT)

    def test_attempts_and_determinism(self):
        attempts=read("runs.json")["attempts"]
        self.assertEqual([a["case"] for a in attempts], PRIMARY+["S4800r","I4800r"])
        for key,n in (("cmd",1),("abi",1),("proxy_base",1),("kernel",3),("motion",6)):
            self.assertEqual(len({r[key] for r in attempts}),n)
        for idx in (0,2):
            self.assertEqual(attempts[idx]["motion"],attempts[6+idx//2]["motion"])
        self.assertAlmostEqual(sum(a["cpu_s"] for a in attempts),34.195208)

    def test_video_inputs_and_clocks(self):
        receipt=read("receipt.json")
        self.assertFalse(receipt["historical_preview"])
        self.assertEqual(receipt["inputs"],{r["method"]:r["motion"] for r in read("runs.json")["attempts"][:3]})
        self.assertEqual(receipt["camera_sha256"],read("../004/c/receipt.json")["full"]["detail"]["camera_sha256"])
        for name,v in receipt["videos"].items():
            self.assertEqual(sha((BASE/name).read_bytes()),v["sha256"])
            self.assertTrue(v["media_contract"])
            self.assertEqual(v["unique_decoded_frames"],480)
            self.assertEqual(int(v["duration_seconds"])*int(v["video_rate"]),480)
        for key in ("ordered_video_packets_sha256","ordered_decoded_sha256"):
            self.assertEqual(len({v[key] for v in receipt["videos"].values()}),1)

    def test_contact_is_not_equivalent_to_stability(self):
        data=rows("I4800")
        self.assertTrue(all(r["roof_ticks"]==40 for r in data[340:]))
        self.assertEqual(summarize("I4800",data)["stable_suffix"],386)
        for r in data[354:386]:
            r["tilt_deg"]=175.
        self.assertEqual(summarize("I4800",data)["stable_suffix"],340)
        data[461]["roof_ticks"]=39
        self.assertEqual(summarize("I4800",data)["stable_suffix"],462)

    def test_archive_faults(self):
        data=rows("I4800")
        for key,value in (("case","S4800"),("P",350),("end_min_s",0),("steps_below",1),
                          ("door_mm",0),("peak_kN",0),("start_mm",float("nan"))):
            faulty=data.copy()
            faulty[351]={**data[351],key:value}
            with self.subTest(key=key),self.assertRaises(ValueError):
                summarize("I4800",faulty)
        with self.assertRaises(ValueError):
            summarize("I4800",data[:-1])

    def test_floor_uses_strict_threshold(self):
        data=rows("I4800")
        data[343]["end_min_mm"]=LIMIT
        self.assertEqual(summarize("I4800",data)["steps_below"],0)
        data[343]["end_min_mm"]-=1e-8
        with self.assertRaisesRegex(ValueError,"step count"):
            summarize("I4800",data)

    def test_gates_fail_independently(self):
        s=read("results.json")["S4800"]
        detail=read("runs.json")["details"]["I4800"]
        synthetic=dict(s,steps_below=0,frames_below=0,peak_kN=1.15*s["peak_kN"],stable_m=s["stable_m"]-.1)
        self.assertEqual(judge(synthetic,s,detail),{})
        for key,value,gate in (("steps_below",1,"clearance"),("frames_below",1,"clearance"),
                               ("peak_kN",210,"peak"),("stable_m",22.1,"slide"),
                               ("max_velocity_diff",1e-9,"solved")):
            self.assertEqual(judge({**synthetic,key:value},s,detail),{gate:False})
        for key,value,gate in (("door_same",False,"door"),("plastic_history",False,"damage"),
                               ("common_prefix",False,"prefix"),("unloaded_drop_mm",.99,"damage"),
                               ("silver_max_roll_deg",120,"silver_upright"),("events",[110,182,339],"load")):
            self.assertEqual(judge(synthetic,s,{**detail,key:value}),{gate:False})


if __name__=="__main__":
    unittest.main()
