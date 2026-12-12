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

    def test_signal_is_not_a_reviewed_grade(self):
        self.r["fat"] = {}
        for f in self.r["findings"]:
            if f["label"] not in (4,6):
                continue
            n = 30 if f["label"] == 6 else 5
            f["fat_infiltration"] = dict(grade=1, evidence=[
                dict(slice=k, pixels=100, bright_pixels=n, low_count=n-1, high_count=n+1)
                for k in (11,12)])
        self.assertFalse(self.pairs())
        data = lib.automatic_rows(self.r, [])
        self.assertIn("Mismo sentido", lib.paired_signal(self.pattern, data, ex._jump))
        self.assertFalse(lib.paired_signal(self.pattern, lib.automatic_rows(self.r,[12]), ex._jump))
        self.assertNotIn("Mercuri 0–4", lib.panel(self.r, ex._jump))

    def test_one_vote_per_pair(self):
        def row(n):
            return dict(pixels=100, bright_pixels=n, low_count=n-1, high_count=n+1)
        data = {}
        for side in ("left", "right"):
            for k in (0,1):
                data[side,k,"vastus lateralis"] = 6,row(20)
                data[side,k,"rectus femoris"] = 4,row(5)
        tally = {}
        lib.paired_signal(self.pattern,data,ex._jump,counts=tally)
        self.assertEqual((tally["covered"],tally["agree"]), (1,1))
        data["right",0,"rectus femoris"] = 4,row(50)
        lib.paired_signal(self.pattern,data,ex._jump,counts=tally)
        self.assertEqual((tally["agree"],tally["uncertain"]), (0,1))
        lib.paired_signal(self.pattern,data,ex._jump,counts=tally,gaps=[True,False])
        self.assertEqual(tally["covered"],0)

    def test_unstable_excluded(self):
        r = example(graded=True)
        r["profiles"] = ex.build_profiles(r)
        self.assertIn('md-matrix',ex.report(r))
        self.assertTrue(lib.automatic_rows(r,[]))
        for f in r["findings"]:
            f["fat_infiltration"]["sensitivity"] = ["revisar"]
        self.assertFalse(lib.automatic_rows(r,[]))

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
