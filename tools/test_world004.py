"""Mutation and clock tests for the public 004-C profile."""
from pathlib import Path
import json
import tempfile
import unittest

from world004 import HERE, build, digest, encode, partition, restore, summarize, trial, validate, window


class SampledWorld(unittest.TestCase):
    def setUp(self):
        self.world = build()
        self.rows = self.world["rows"]
        self.receipt = json.loads((HERE/"receipt.json").read_text())["public"]

    def test_reopen_and_reindex(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"tape.json"
            self.assertEqual(trial(None,path), self.receipt)
            self.assertEqual(restore(path,self.receipt["sha256"]), self.world)
            with self.assertRaises(FileExistsError):
                trial(None,path)
            path.write_bytes(path.read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError,"bytes"):
                restore(path,self.receipt["sha256"])

    def test_non_aligned_clocks(self):
        for hz in (120,10,24):
            tape = [r for group in partition(self.rows,hz) for r in group]
            self.assertEqual(tape,self.rows)
            self.assertEqual(summarize(tape),self.receipt["events"])
            self.assertEqual(window(tape,hz,4*hz-1)[-1]["p"],479)
            with self.assertRaises(ValueError):
                window(tape,hz,4*hz)
        self.assertEqual([r["p"] for r in window(tape,24,38)],[190,191,192,193,194])
        self.assertEqual(window(tape,10,16)[0]["p"],192)
        self.assertEqual(summarize(tape[::12])["curb_N"]["positive"],0)
        self.assertEqual(summarize(tape[::5])["curb_N"]["positive"],3)

    def test_clock_and_coverage(self):
        self.rows[182]["p"]+=1
        with self.assertRaisesRegex(ValueError,"time index"):
            validate(self.world)
        self.rows[182]["p"]=182
        self.rows.append(dict(self.rows[-1],p=480))
        with self.assertRaisesRegex(ValueError,"coverage"):
            validate(self.world)
        del self.rows[-2:]
        with self.assertRaisesRegex(ValueError,"coverage"):
            validate(self.world)

    def test_identity_and_support(self):
        self.world["header"]["objects"].update(A="silver",B="blue")
        with self.assertRaisesRegex(ValueError,"identity"):
            validate(self.world)
        self.world["header"]["objects"].update(A="blue",B="silver")
        self.rows[183]["wheel_condition"]="A/front-left-tire"
        with self.assertRaisesRegex(ValueError,"wheel witness"):
            validate(self.world)

    def test_lost_channels(self):
        del self.rows[182]["load_N"]["curb_N"]
        with self.assertRaisesRegex(ValueError,"channel"):
            validate(self.world)
        self.rows[182]["load_N"]["curb_N"]=0
        with self.assertRaisesRegex(ValueError,"approved"):
            validate(self.world,self.receipt["sha256"])

    def test_door_reset_without_new_contact(self):
        self.rows[330]["A"]["door_mm"]=0
        with self.assertRaisesRegex(ValueError,"reset"):
            validate(self.world)

    def test_unloaded_growth(self):
        self.rows[149]["load_N"]["side_N"]=0
        self.rows[150]["A"]["door_mm"]+=.01
        with self.assertRaisesRegex(ValueError,"unsupported"):
            validate(self.world)

    def test_mutation_after_reload(self):
        expected=digest(self.world)
        self.rows[-1]["A"]["scan_gap_mm"]=0.0
        with self.assertRaisesRegex(ValueError,"approved"):
            validate(self.world,expected)

    def test_load_shift_at_unchanged_time_indices(self):
        loads = [r["load_N"]["curb_N"] for r in self.rows]
        for r,value in zip(self.rows,loads[1:]+loads[:1]):
            r["load_N"]["curb_N"] = value
        for expected in (None, self.receipt["sha256"], digest(self.world)):
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError,"approved"):
                validate(self.world,expected)

    def test_recomputed_checksum_does_not_authorize_an_edit(self):
        self.rows[120]["A"]["scan_gap_mm"] += .01
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"changed.json"
            path.write_bytes(encode(self.world))
            with self.assertRaisesRegex(ValueError,"approved"):
                restore(path,digest(self.world))


if __name__=="__main__":
    unittest.main()
