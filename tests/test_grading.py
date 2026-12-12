"""Synthetic tests for the muscle contour and fat measurements."""
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from muscledecode.grading import grade_findings
from muscledecode.io_dicom import Volume, read_pdff, read_reference_labels, to_nifti


class FatGradingTest(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((64, 72))
        body = ((y - 31) / 28)**2 + ((x - 35) / 30)**2
        image = np.where(body < 0.6, 60., np.where(body < 1, 160., 0.))
        data = np.broadcast_to(image.astype(np.float32), (3, 64, 72)).copy()
        self.vol = Volume(data, (1., 1., 3.), np.diag([1., 1., 3., 1.]),
                          meta={"series_description": "Axial T1"})
        self.labels = np.zeros(data.shape, dtype=np.int16)
        self.labels[:, 24:34, 22:32] = 1
        self.labels[:, 25:35, 40:50] = 2
        self.vol.data[:, 24:26, 22:32] = 160
        self.vol.data[:, 28:32, 24:29] = 160
        self.hole = np.s_[:, 28:32, 24:29]

    def grade(self, labels=None, pdff=None, *, manual=False):
        masks = self.labels if labels is None else labels
        confidence = None if manual else np.ones(masks.shape, dtype=np.float32)
        findings = [{"label": label, "is_bone": False, "status": "identificado",
                     "slices": list(range(len(masks)))} for label in (1, 2)]
        grade_findings(self.vol, {"labels": masks, "confidence": confidence, "tta_agree": confidence},
                       findings, [], pdff=pdff)
        return findings[0]["fat_infiltration"]

    def test_no_recovery_across_acquisition_gaps(self):
        self.vol.meta["gap_after"] = [True, True, False]
        labels = self.labels.copy()
        labels[self.hole] = 0
        self.assertIsNone(self.grade(labels)["grade"])

    def test_unknown_sequence(self):
        self.vol.meta = {}
        self.assertIsNone(self.grade()["grade"])

    def test_recovers_enclosed_hole_across_slices(self):
        complete = self.grade()
        incomplete = self.labels.copy()
        incomplete[self.hole] = 0
        result = self.grade(incomplete)
        self.assertEqual((complete["bright_pct"], complete["grade"]), (40, 2))
        self.assertEqual((result["bright_pct"], result["grade"]), (40, 2))
        self.assertEqual(result["original_pct"], 25)
        self.assertEqual((result["before"]["bright_pct"], result["before"]["grade"]), (25, 1))
        self.assertEqual(result["recovered_pixels"], 60)
        expected = np.flatnonzero((self.labels[0] == 1) & (incomplete[0] == 0))
        np.testing.assert_array_equal(result["evidence"][0]["added"], expected)
        self.assertTrue(np.all(incomplete[self.hole] == 0))

    def test_preserves_open_border_and_other_labels(self):
        open_edge = self.labels.copy()
        open_edge[:, 24:26, 22:32] = 0
        result = self.grade(open_edge)
        self.assertEqual((result["bright_pct"], result["grade"], result["recovered_pixels"]), (25, 1, 0))
        occupied = self.labels.copy()
        occupied[self.hole] = 2
        result = self.grade(occupied)
        self.assertEqual((result["bright_pct"], result["recovered_pixels"]), (25, 0))

    def test_honors_expert_contour_without_automatic_recovery(self):
        incomplete = self.labels.copy()
        incomplete[self.hole] = 0
        retained = self.grade(incomplete, manual=True)
        corrected = self.grade(self.labels, manual=True)
        self.assertEqual((retained["bright_pct"], retained["recovered_pixels"]), (25, 0))
        self.assertEqual((corrected["bright_pct"], corrected["grade"]), (40, 2))
        self.assertIsNone(corrected["before"])

    def test_excludes_large_or_unsupported_hole(self):
        large = self.labels.copy()
        large[:, 26:32, 24:30] = 0
        result = self.grade(large)
        self.assertIsNone(result["grade"])
        self.assertEqual(result["excluded_hole_slices"], 3)
        self.assertIsNotNone(result["before"]["grade"])
        unsupported = self.labels.copy()
        unsupported[self.hole] = 0
        unsupported[1:, 24:34, 22:32] = 0
        unsupported[1:, 24:34, 12:22] = 1
        result = self.grade(unsupported)
        self.assertEqual(result["excluded_hole_slices"], 1)
        self.assertEqual(result["recovered_pixels"], 0)

    def test_before_retains_the_original_cuts(self):
        incomplete = self.labels.copy()
        incomplete[0, 26:32, 24:30] = 0
        result = self.grade(incomplete)
        self.assertEqual(result["excluded_hole_indices"], [0])
        self.assertEqual([row["slice"] for row in result["before"]["evidence"]], [0, 1, 2])
        self.assertEqual([row["slice"] for row in result["evidence"]], [1, 2])
        expected = 100 * (20 + 40 + 40) / (64 + 100 + 100)
        self.assertAlmostEqual(result["before"]["bright_pct"], expected)
        self.assertEqual(result["bright_pct"], 40)

    def test_reports_sensitivity_without_changing_central_grade(self):
        self.vol.data[self.hole] = 110
        result = self.grade()
        self.assertEqual((result["grade"], result["grade_range"]), (2, (1, 2)))

    def test_influential_slice(self):
        self.vol.data[0,24:34,22:32] = 60
        estimate = self.grade()
        self.assertIn(0, estimate["influential"])
        self.assertTrue(estimate["sensitivity"])

    def test_pdff_remains_available_with_poor_t1_contrast(self):
        pdff = np.where(self.vol.data == 160, 80., 10.).astype(np.float32)
        self.vol.data[self.vol.data > 0] = 60
        incomplete = self.labels.copy()
        incomplete[self.hole] = 0
        result = self.grade(incomplete, pdff)
        self.assertIsNone(result["grade"])
        self.assertAlmostEqual(result["pdff"]["pct"], 38)
        self.assertEqual(len(result["pdff"]["evidence"]), 3)
        pdff[self.hole] = np.nan
        self.assertIsNone(self.grade(incomplete, pdff)["pdff"])

    def test_pdff_file_checks_grid_and_units(self):
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / "pdff.nii")
            source = np.full(self.vol.data.shape, 0.375, dtype=np.float32)
            nib.save(to_nifti(self.vol, source), path)
            np.testing.assert_allclose(read_pdff(path, self.vol, in_percent=False), 37.5)
            source *= 100
            nib.save(to_nifti(self.vol, source), path)
            np.testing.assert_allclose(read_pdff(path, self.vol, in_percent=True), 37.5)
            with self.assertRaisesRegex(ValueError, "unidad"):
                read_pdff(path, self.vol, in_percent=False)
            affine = self.vol.affine.copy()
            affine[0, 3] = 1
            nib.save(nib.Nifti1Image(source.transpose(2, 1, 0), affine), path)
            with self.assertRaisesRegex(ValueError, "cuadrícula"):
                read_pdff(path, self.vol, in_percent=True)

    def test_reference_contour_file_requires_integer_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / "contours.nii")
            nib.save(to_nifti(self.vol, self.labels), path)
            np.testing.assert_array_equal(read_reference_labels(path, self.vol), self.labels)
            nib.save(to_nifti(self.vol, self.labels.astype(np.float32) * 0.3), path)
            with self.assertRaisesRegex(ValueError, "enteras"):
                read_reference_labels(path, self.vol)
