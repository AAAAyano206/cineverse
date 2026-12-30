"""Check cross-report claims using only the public files and Python's standard library."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import unittest

BASE = Path(__file__).resolve().parents[1] / "research/004"


def document(path):
    return json.loads((BASE / path).read_bytes())


def table(path):
    with (BASE / path).open(newline="") as f:
        return list(csv.DictReader(f))


class PublishedEvidence(unittest.TestCase):
    def test_frozen_inputs_and_verdicts(self):
        expected = {
            "protocol.md": "095f9c691fada02889171fdc597cefa53babb4f8fe95742d02c3404ef11c5dbc",
            "a/design.md": document("a/report.json")["design_sha256"],
            "b/design.md": document("b/inputs.json")["design_sha256"],
            "c/design.md": "c93337ff8c05343bdb5bbadf52ed2ea3549a8192c37804fade679ea37eaa0fd8",
            "d/protocol.md": "c23e02983329b526d87a31b125afb6351cc6145d7a948e81a9df0b42fc557ba8",
            "e/design.md": "8b10bca4687c67ef7aab90aedaf72bf97ee0f32801cb248193c55b42dc79a41d",
            "panels.json": "9028f0a98f056953a2cc7f47e51614837946bd4ff9ca19b53c205c27ba4dcf9c",
            "sealed.md": "8ad56653f48350053799f0cbf783cffbbe79bc8b4c17730d2a22e263f5754f87",
            "supplement.json": "1c4e805e87cdf9119f5ff13f3b28c24a9568536cf5a43f0b9115dd9016730b8e",
            "supplement.md": "bb2e0a410ecd4b0499cb4c920c32b021ebb465608b866b38fc77fe095ec9f892",
            "a/lateral.mp4": "2d185bba8a2c43582a60927ec994331f78023d15655d268c9e8d92a49fcf69a0",
        }
        for name, digest in expected.items():
            self.assertEqual(hashlib.sha256((BASE / name).read_bytes()).hexdigest(), digest, name)

    def test_contact_counts_timing_and_drift(self):
        cases = table("a/cases.csv")
        results = document("a/report.json")
        self.assertEqual([r["case"] for r in cases], [f"A{i:02}" for i in range(1,10)])
        self.assertLess(results["prediction_sealed_at_utc"], results["reference_started_at_utc"])
        self.assertFalse(results["local_gate_pass"])
        self.assertEqual(sum(r["reference_contact"] == "True" for r in cases), 6)
        for model, correct in (("u_main",7), ("constant_velocity",9)):
            scores = []
            for r in cases:
                ref = r["reference_contact"] == "True"
                pred = r[model+"_contact"] == "True"
                label = ("T" if pred == ref else "F") + ("P" if pred else "N")
                self.assertEqual(label, r[model+"_class"])
                scores.append(label)
            for label in ("TP","TN","FP","FN"):
                self.assertEqual(scores.count(label),results["metrics"][model][label.lower()])
            self.assertEqual(scores.count("TP")+scores.count("TN"),correct)
            errors = [abs(float(r[model+"_first_s"])-float(r["reference_first_s"])) for r in cases
                      if r["u_main_class"] == r["constant_velocity_class"] == "TP"]
            self.assertEqual(len(errors),4)
            self.assertAlmostEqual(mean(errors),.040625)
        missed = [r for r in cases if r["u_main_class"] == "FN"]
        self.assertEqual([r["case"] for r in missed],["A05","A06"])
        curves = table("a/lateral.csv")
        self.assertEqual(len(curves),82)
        for r,drift in zip(missed,(197,198),strict=True):
            path = [p for p in curves if p["case"] == r["case"]]
            self.assertEqual([float(p["t_s"]) for p in path],[i/10 for i in range(41)])
            self.assertLess(.8,float(r["reference_first_s"]))
            self.assertEqual(float(path[8]["reference_m"]),float(r["offset_m"]))
            self.assertEqual(round(1000*(float(path[8]["model_m"])-float(r["offset_m"]))),drift)

    def test_roof_clocks_and_readback(self):
        base = table("../001/motion.csv")
        roof = table("b/clearance.csv")
        receipts = document("c/receipt.json")
        self.assertEqual(len(base),480)
        for p,(m,r) in enumerate(zip(base,roof,strict=True)):
            self.assertEqual(m["P"],str(p))
            self.assertEqual(r["P"],m["P"])
            self.assertEqual(float(m["roof_N"])>0,bool(r["last_mm"]))
            self.assertAlmostEqual(float(m["scan_gap_mm"]),float(r["scan_mm"]),places=5)
            self.assertAlmostEqual(float(m["node_gap_mm"]),float(r["node_mm"]),places=5)
        for key in ("side_N","curb_N","roof_N"):
            active = [p for p,r in enumerate(base) if float(r[key])>0]
            for profile in receipts.values():
                event = profile["events"][key]
                self.assertEqual((event["first"],event["positive"]),(active[0],len(active)))
                self.assertEqual(event["peak"],max(active,key=lambda p:float(base[p][key])))
                for hz in (10,24,120):
                    groups = profile["clocks"][str(hz)]
                    self.assertEqual(groups["groups"]*groups["per_group"],480)
                    self.assertEqual(groups["first_sample_only"][key]["positive"],
                                     sum(p%(120//hz)==0 for p in active))
        normal,slow = document("c/media.json")
        for field in ("ordered_decoded_sha256","ordered_video_packets_sha256"):
            self.assertEqual(normal[field],slow[field])
        for media,rate in ((normal,120),(slow,24)):
            self.assertTrue(media["media_contract"])
            self.assertEqual(media["unique_decoded_frames"],480)
            self.assertEqual(int(media["duration_seconds"])*rate,480)
            self.assertEqual(int(media["video_rate"]),rate)

    def test_anonymous_sources(self):
        sources = document("d/sources.json")["files"]
        hashes = {item["cache"]:item["sha256"] for item in sources.values()}
        panels = document("panels.json")
        self.assertEqual(panels["K9"]["samples"],list(range(1,7)))
        self.assertEqual(panels["V3"]["samples"],list(range(0,480,20)))
        for panel in panels.values():
            for name,digest in zip(panel["files"],panel["sha256"],strict=True):
                self.assertEqual(hashes["media/"+name],digest)
        for name,digest in document("supplement.json").values():
            self.assertEqual(hashes["media/"+name],digest)
        report = document("d/report.json")
        self.assertEqual(len(sources),report["verified_files"])
        for key in ("R115","BA46"):
            self.assertFalse(report[key]["admitted"])
            self.assertTrue(report[key]["first_blocker"].startswith("top:"))

    def test_door_order_and_holds(self):
        rays = table("e/rays.csv")
        self.assertEqual(len(rays),235)
        for a,b,c in zip(rays,table("e/crosscheck.csv"),table("../001d/facing.csv"),strict=True):
            for k in ("token","node","P"):
                self.assertEqual((a[k],b[k]),(c[k],c[k]))
            self.assertEqual((a["order"],a["fine_order"]),(b["smooth_order"],b["smooth_order"]))
            self.assertEqual(a["visibility"],"unknown")
            self.assertEqual(a["held"]=="1", a["token"] in ("20","21"))
        free = [r for r in rays if r["held"]=="0"]
        risk = [r for r in free if r["order"]=="front"]
        self.assertEqual((len(free),len(risk)),(160,35))
        self.assertEqual({r["part"] for r in risk},{"A/RL/tread"})
        self.assertEqual(min(int(r["P"]) for r in risk),280)


if __name__ == "__main__":
    unittest.main()
