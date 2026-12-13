"""Unit tests for muscledecode.grading on small synthetic volumes (no patient data)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from muscledecode import grading  # noqa: E402
from muscledecode.io_dicom import Volume  # noqa: E402

LEAN, FAT = 100.0, 400.0


def make(fat_share=0.0, other_fat_share=0.0, fat_value=FAT, slices=4, seed=0):
    """Two 'legs': each a disc of subcutaneous fat around two muscles (labels 1 and 2)."""
    rng = np.random.default_rng(seed)
    Z, H, W = slices, 96, 96
    data = np.zeros((Z, H, W), np.float32)
    labels = np.zeros((Z, H, W), np.int32)
    yy, xx = np.mgrid[:H, :W]
    r = np.hypot(yy - 48, xx - 48)
    for k in range(Z):
        data[k][r < 40] = fat_value + rng.normal(0, 5, (r < 40).sum())          # subcutaneous fat
        m1 = (r < 30) & (xx < 48)
        m2 = (r < 30) & (xx >= 48)
        for m, lab, share in ((m1, 1, fat_share), (m2, 2, other_fat_share)):
            data[k][m] = LEAN + rng.normal(0, 5, m.sum())
            fatty = m & (rng.random((H, W)) < share)
            data[k][fatty] = fat_value + rng.normal(0, 5, fatty.sum())
            labels[k][m] = lab
    vol = Volume(data, (1.0, 1.0, 5.0), np.diag([-1.0, -1.0, 5.0, 1.0]), meta={})
    seg = {"labels": labels, "confidence": np.ones(data.shape, np.float16),
           "tta_agree": np.ones(data.shape, np.float16)}
    findings = [{"label": lab, "is_bone": False, "status": "identificado", "slices": list(range(Z)),
                 "name_es": f"m{lab}"} for lab in (1, 2)]
    return vol, seg, findings


class GradingTest(unittest.TestCase):
    def grade(self, *a, **k):
        vol, seg, findings = make(*a, **k)
        summary = grading.grade_findings(vol, seg, findings, [])
        return summary, {f["label"]: f["fat"] for f in findings}

    def test_healthy_is_grade_0(self):
        _, fat = self.grade(0.0, 0.0)
        self.assertEqual(fat[1]["grade"], 0)
        self.assertLess(fat[1]["pct"], grading.PRESERVED_MAX_PCT)

    def test_known_share_gives_expected_grade(self):
        for share, expected in ((0.15, 1), (0.45, 2), (0.8, 3)):
            _, fat = self.grade(share, 0.0)
            self.assertEqual(fat[1]["grade"], expected, (share, fat[1]["pct"]))
            self.assertAlmostEqual(fat[1]["pct"], 100 * share, delta=6)

    def test_diffuse_disease_keeps_lean_reference(self):
        # both muscles heavily infiltrated: the 10th-percentile lean reference must still find lean tissue
        _, fat = self.grade(0.7, 0.6)
        self.assertEqual(fat[1]["grade"], 3)
        self.assertAlmostEqual(fat[1]["pct"], 70, delta=8)

    def test_fat_suppressed_series_is_not_gradable(self):
        summary, fat = self.grade(0.3, 0.0, fat_value=60.0)   # fat darker than muscle (STIR-like)
        self.assertFalse(summary["series_gradable"])
        self.assertIsNone(fat[1]["grade"])
        self.assertIn("supresión grasa", fat[1]["reason"])

    def test_inversion_recovery_series_is_not_gradable(self):
        vol, seg, findings = make(0.3, 0.0)
        vol.meta["scanning_sequence"] = ["SE", "IR"]
        summary = grading.grade_findings(vol, seg, findings, [])
        self.assertFalse(summary["series_gradable"])
        self.assertIn("inversión-recuperación", findings[0]["fat"]["reason"])

    def test_doubtful_muscle_is_graded_as_orientative(self):
        vol, seg, findings = make(0.3, 0.0)
        findings[0]["status"], findings[0]["reasons"] = "dudoso", ["confianza media 0.55 < 0.6"]
        grading.grade_findings(vol, seg, findings, [])
        self.assertIsNotNone(findings[0]["fat"]["grade"])
        self.assertIn("orientativo", findings[0]["fat"]["flags"][0])

    def test_unassessable_contour_is_not_graded(self):
        vol, seg, findings = make(0.3, 0.0)
        findings[0]["status"] = "no evaluable"
        grading.grade_findings(vol, seg, findings, [])
        self.assertIsNone(findings[0]["fat"]["grade"])
        self.assertIn("no fiable", findings[0]["fat"]["reason"])

    def test_missing_muscle_is_unassessable(self):
        vol, seg, findings = make(0.0, 0.0)
        missing = [{"name_es": "x"}]
        grading.grade_findings(vol, seg, findings, missing)
        self.assertIsNone(missing[0]["fat"]["grade"])


if __name__ == "__main__":
    unittest.main()
