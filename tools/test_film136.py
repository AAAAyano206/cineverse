"""Negative controls independent of the private media."""
import unittest
from unittest.mock import patch
import check136 as audit


class PlateArchive(unittest.TestCase):
    def test_veto(self):
        result=audit.verify()
        self.assertEqual(result['questions'],100)
        self.assertFalse(result['joint_acceptance'])
        self.assertEqual(result['accepted_seconds'],0)

    def test_recovery_cannot_be_enabled_without_support(self):
        reader=audit.read
        def confuse(path):
            item=reader(path)
            if path=='recover/decision.json':
                item['adopted']=True
            return item
        with patch.object(audit,'read',confuse):
            with self.assertRaisesRegex(ValueError,'recovery rejection'):
                audit.verify()

    def test_wrong_column_mapping_is_blocked(self):
        reader=audit.read
        def swap(path):
            item=reader(path)
            if path=='screen/key.json':
                item['columns'].reverse()
            return item
        with patch.object(audit,'read',swap):
            with self.assertRaisesRegex(ValueError,'screen key'):
                audit.verify()

    def test_coverage_and_reverse_are_independent(self):
        x={'matched':114,'reverse':0,'stop_px':.1,'road_max':1.2}
        self.assertTrue(audit.qualify(x))
        for key,value in [('matched',113),('reverse',1),('stop_px',2.001),('road_max',1.51)]:
            self.assertFalse(audit.qualify(dict(x,**{key:value})))
