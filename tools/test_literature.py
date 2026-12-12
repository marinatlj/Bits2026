import unittest

from muscledecode import literature as lib, explainability as ex
from muscledecode.example import example


class LiteratureTests(unittest.TestCase):
    def setUp(self):
        r = self.r = example()
        r["profiles"] = ex.build_profiles(r)
        self.pattern = next(p for p in lib.PATTERNS if p["code"] == "RYR1")
        self.grade = dict(slice=12, scale="Mercuri-0-4", grade=0, basis="Simulación", reviewed=True)
        r["fat"] = {4: [self.grade], 6: [dict(self.grade, grade=2)]}

    def pairs(self):
        return list(lib.contrasts(self.pattern, lib.observations(self.r)))

    def test_traceable(self):
        self.assertEqual(len(lib.PATTERNS), 10)
        self.assertEqual(self.pairs()[0][-1], "Mismo sentido")
        html = ex.report(self.r)
        self.assertIn("Contrastes observados", html)
        self.assertIn("noc15020_1171_1179.pdf", html)
        self.assertEqual(ex.audit(self.r, html)[:3], (0,0,0))
        self.grade["grade"] = 3
        self.assertEqual(self.pairs()[0][-1], "Sentido contrario")
        self.grade["grade"] = 2
        self.assertEqual(self.pairs()[0][-1], "Sin diferencia")

    def test_incompatible(self):
        for key, value in [("slice", 11), ("scale", "PDFF"), ("grade", 5), ("grade", False),
                           ("basis", ""), ("reviewed", False)]:
            self.r["fat"][4] = [dict(self.grade, **{key:value})]
            self.assertFalse(self.pairs())
        self.r["fat"][4] = [self.grade, self.grade]
        self.assertFalse(self.pairs())
        self.r["fat"] = {}
        self.assertIn("Sin grados comparables", ex.report(self.r))

    def test_side_and_quality(self):
        self.r["fat"][3] = self.r["fat"].pop(4)
        self.assertFalse(self.pairs())
        self.r["fat"][4] = self.r["fat"].pop(3)
        self.r["profiles"][4][12]["agreement"] = 0.1
        self.assertFalse(self.pairs())
