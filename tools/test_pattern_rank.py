"""Known synthetic signal patterns, not labelled clinical controls."""
import unittest
from muscledecode import literature as lib, explainability as ex, grading
from muscledecode.example import example


def evaluate(r):
    grading.grade_findings(r["volume"], r["seg"], r["findings"], [])
    r["profiles"] = ex.build_profiles(r)
    data = lib.automatic_rows(r, [])
    scores = {}
    for p in lib.PATTERNS:
        counts = {}
        lib.paired_signal(p, data, lambda *args: "", counts=counts)
        scores[p["code"]] = counts
    return lib.rank_scores([scores])


class PatternTests(unittest.TestCase):
    def test_equal_signal_does_not_rank(self):
        r = example()
        r["volume"].data[r["seg"]["labels"] > 0] = 110
        scores = evaluate(r)
        self.assertTrue(scores)
        self.assertFalse(lib.top_k(scores, 3))

    def test_asymmetric_bright_focus(self):
        r = example()
        scores = evaluate(r)
        self.assertGreater(scores["RYR1"], 0)
        self.assertIn("md-priority", ex.report(r))

    def test_no_evidence_or_tie_at_boundary(self):
        self.assertEqual(lib.top_k({"a": 0, "b": -0.5},3),set())
        tied = dict(a=0.5,b=0.5,c=0.1,d=0.1)
        self.assertEqual(lib.top_k(tied,1),set())
        self.assertEqual(lib.top_k(tied,3),{"a","b"})

    def test_repeated_series_and_laterality(self):
        a,b = "soleus", "tibialis anterior"
        record = {"p":dict(votes={(a,b,"left"):1}, total=2)}
        self.assertEqual(lib.rank_scores([record]*4),{"p":0.25})
        record["p"]["votes"][a,b,"right"] = -1
        self.assertEqual(lib.rank_scores([record]),{"p":0})

    def test_low_reliability_excluded_from_comparisons(self):
        r = example()
        seg = r["seg"]
        seg["confidence"][seg["labels"]==6] = 0.1
        evaluate(r)
        f = next(f for f in r["findings"] if f["label"]==6)
        self.assertTrue(f["fat"]["evidence"])
        self.assertFalse(any(label == 6 for label, _ in lib.automatic_rows(r, []).values()))

    def test_ir_abstains(self):
        r = example()
        r["volume"].meta["scanning_sequence"] = ["IR"]
        self.assertFalse(evaluate(r))
        self.assertIn("inversión-recuperación", ex.report(r))
        self.assertNotIn("md-priority", ex.report(r))

    def test_no_unintended_cross_region_pairs(self):
        p = next(p for p in lib.PATTERNS if p["code"] == "RYR1")
        self.assertIn(("soleus","tibialis anterior"),lib.pattern_pairs(p))
        self.assertNotIn(("soleus","rectus femoris"),lib.pattern_pairs(p))
