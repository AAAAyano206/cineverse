"""Confirm the historical candidate stays blocked despite full spatial coverage."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

from door_facing import audit, read_facing


class FacingChecks(unittest.TestCase):
    def test_nonpositive_and_sensitive_are_not_disjoint(self):
        rows = read_facing()
        self.assertEqual(audit(rows, verbose=False), [20, 21])
        nonpositive = [(int(p), int(n)) for _, n, p, _, _, c in rows if float(c) <= 0]
        sensitive = [(int(p), int(n)) for _, n, p, _, _, c in rows if abs(float(c)) <= .1]
        self.assertEqual(nonpositive, [(p, n) for p in range(348, 365) for n in range(3)])
        self.assertEqual(sensitive, [(p, n) for p in range(341, 357) for n in range(3)])
        self.assertEqual(len(set(nonpositive) & set(sensitive)), 27)

    def test_inconsistent_sign_and_missing_row_stop(self):
        rows = read_facing()
        with self.assertRaises(ValueError):
            audit(rows[:-1], verbose=False)
        rows[0][-1] = str(-float(rows[0][-1]))
        with self.assertRaises(ValueError):
            audit(rows, verbose=False)

    def test_export_is_blocked_and_diagnostics_labelled(self):
        cmd = [sys.executable, "-B", str(Path(__file__).with_name("swept.py"))]
        blocked = subprocess.run([*cmd, "--weights"], capture_output=True, text=True)
        self.assertEqual(blocked.returncode, 1)
        self.assertEqual(blocked.stdout, "")
        self.assertIn("[20, 21]", blocked.stderr)
        result = json.loads(subprocess.check_output([*cmd, "--diagnostic-weights"]))
        self.assertTrue(result["diagnostic_only"])
        self.assertEqual(result["held"], [20, 21])
        self.assertEqual(sum(len(p["cells"]) for w in result["windows"] for p in w["points"]), 122)


if __name__ == "__main__":
    unittest.main()
