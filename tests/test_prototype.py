import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from muscle_decode.__main__ import main
from muscle_decode.dicom import CASES, DecodeError, Slice, build_stack, discover, series_folder
from muscle_decode.evaluation import Reference, evaluate, find_reference_slice, read_reference
from muscle_decode.segmentation import (
    MUSCLES, REVIEW_STATES, channel_codes, lateral_conflicts, masks_on_original_grid, slice_transforms,
)


def example_slice(uid, z, col=(1, 0, 0), row=(0, 1, 0)):
    return Slice(Path("synthetic.dcm"), uid, "frame", (5, 9), np.array([10, 20, z]),
                 np.array(col), np.array(row), (1.25, 0.7), 3.0)


class GeometryTests(unittest.TestCase):
    def test_direct_series_path_is_only_for_development(self):
        source = Path("in", "tk2__MR_TRAT1_TSE_muslo")
        self.assertEqual(series_folder(None, "development", source), source.resolve())
        with self.assertRaisesRegex(DecodeError, "solo se admite en desarrollo"):
            series_folder(None, "evaluation", source)

    def test_physical_order_and_midpoint_with_descending_normal(self):
        slices = [example_slice(str(i), z, col=(-1, 0, 0)) for i, z in enumerate([20, 2, 13, 3])]
        stack = build_stack("test", slices)
        np.testing.assert_array_equal(stack.positions, [2, 3, 13, 20])
        self.assertEqual(stack.midpoint, 2)
        self.assertEqual(stack.slices[stack.midpoint].uid, "2")

    def test_dicom_row_column_spacing_and_ras_signs(self):
        slc = example_slice("1", 42, col=(-1, 0, 0))
        ras = slc.affine_ras(3) @ [2, 4, 0, 1]
        np.testing.assert_allclose(ras, [-8.6, -25, 42, 1])
        self.assertEqual(slc.edge_labels(), ("Izq.", "Der.", "Ant.", "Post."))

    def test_refuses_duplicate_positions_and_non_axial_stack(self):
        with self.assertRaisesRegex(DecodeError, "repetidos"):
            build_stack("test", [example_slice("0", 1), example_slice("1", 1)])
        with self.assertRaisesRegex(DecodeError, "axial"):
            build_stack("test", [example_slice("0", 1, row=(0, 0, 1))])

    def test_lateral_conflicts_use_patient_coordinates(self):
        slc = example_slice("1", 42, col=(-1, 0, 0))
        masks = {code: np.zeros(slc.shape, dtype=bool) for code in MUSCLES}
        masks[7131][2, 1] = True
        masks[7132][2, 7] = True
        self.assertEqual(lateral_conflicts(slc, masks), set())
        masks[7131], masks[7132] = masks[7132], masks[7131]
        self.assertEqual(lateral_conflicts(slc, masks), {7131, 7132})

    @unittest.skipUnless(importlib.util.find_spec("pydicom"), "requires pydicom")
    def test_groups_by_dicom_series_not_filename(self):
        from pydicom.dataset import Dataset
        from pydicom.uid import MRImageStorage

        headers = {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            series_path = root / CASES["development"]
            series_path.mkdir(parents=True)
            for name, series, z in (("a", "1.2", 10), ("b", "1.3", 0), ("c", "1.2", 3)):
                source = series_path / f"{name}.dcm"
                source.touch()  # Only the name exists on disk. DICOM headers are mocked in memory.
                data = Dataset()
                data.SeriesInstanceUID = series
                data.SOPClassUID = MRImageStorage
                data.SOPInstanceUID = f"{series}.{z}"
                data.ImagePositionPatient = [0, 0, z]
                data.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
                data.PixelSpacing = [1, 1]
                data.Rows = data.Columns = 32
                headers[source.resolve()] = data

            def read_header(source, *, stop_before_pixels, specific_tags):
                self.assertEqual(source.mode, "rb")
                self.assertTrue(stop_before_pixels)
                self.assertNotIn("PixelData", specific_tags)
                return headers[Path(source.name).resolve()]

            with patch("pydicom.dcmread", side_effect=read_header):
                stacks, rejected = discover(root, "development")
                direct_stacks, direct_rejected = discover(None, "development", series_path)
        self.assertEqual(rejected, 0)
        self.assertEqual(direct_rejected, 0)
        self.assertEqual([stack.uid for stack in stacks], ["1.2", "1.3"])
        self.assertEqual([stack.uid for stack in direct_stacks], ["1.2", "1.3"])
        self.assertEqual([slc.uid for slc in stacks[0].slices], ["1.2.3", "1.2.10"])


class ModelTests(unittest.TestCase):
    def test_headless_check_uses_middle_slice_and_reports_only_success(self):
        middle = example_slice("middle", 3)
        stack = build_stack("series", [example_slice("top", 6), middle, example_slice("bottom", 0)])
        pixels = np.ones(middle.shape, dtype=np.float32)
        arguments = [
            "muscle_decode", "--development-series-dir", "unused",
            "--weights", "weights.pth", "--gpu-check",
        ]
        with (
            patch.object(sys, "argv", arguments),
            patch.dict("os.environ", {}, clear=True),
            patch("logging.disable"),
            patch("warnings.simplefilter"),
            patch("pathlib.Path.is_file", return_value=True),
            patch("muscle_decode.dicom.discover", return_value=([stack], 0)),
            patch("muscle_decode.dicom.read_pixels", return_value=(pixels, None)) as read,
            patch("muscle_decode.segmentation.MuscleMap") as model,
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
        ):
            self.assertEqual(main(), 0)
        read.assert_called_once_with(middle)
        mask_input, affine = model.return_value.predict.call_args.args
        self.assertIs(mask_input, pixels)
        np.testing.assert_allclose(affine, middle.affine_ras(3))
        self.assertEqual(
            stdout.getvalue(),
            "Comprobación CUDA completada. Falta la revisión visual de los contornos.\n",
        )

    def test_map_uses_sorted_codes_including_other_muscles(self):
        config = {"labels": [{"value": value} for value in (200, *MUSCLES)],
                  "model": {"out_channels": 8}}
        np.testing.assert_array_equal(channel_codes(config), [0, 200, *sorted(MUSCLES)])
        config["model"]["out_channels"] -= 1
        with self.assertRaises(ValueError):
            channel_codes(config)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "monai", "nibabel")),
                         "requires torch, MONAI and nibabel")
    def test_model_grid_roundtrip_with_asymmetric_phantom(self):
        import torch
        from monai.data import MetaTensor

        pixels = np.zeros((40, 60), dtype=np.float32)
        pixels[9:21, 33:47] = 9
        pixels[21:33, 5:18] = 2
        affine = example_slice("1", 60).affine_ras(3)
        prepare, restore = slice_transforms((0.85, 0.8))
        data = prepare({"image": MetaTensor(pixels.T[None, ..., None].copy(), affine=affine)})
        signal = data["image"].as_tensor()
        codes = np.array([0, *sorted(MUSCLES)])
        logits = torch.zeros((len(codes), *signal.shape[1:]))
        logits[1] = signal[0]
        data["scores"] = logits
        masks = masks_on_original_grid(restore(data)["scores"], codes, pixels.shape, affine)
        self.assertTrue(masks[7101][14, 40])
        self.assertFalse(masks[7101][25, 12])
        self.assertEqual(masks[7101].shape, pixels.shape)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.array([[True, True], [False, False]])
        self.review = dict.fromkeys(MUSCLES, REVIEW_STATES[1])

    def test_dice_omissions_and_abstentions(self):
        refs = {code: self.mask for code in MUSCLES}
        refs[7132] = None
        pred = {code: self.mask.copy() for code in MUSCLES}
        pred[7101][:] = False
        pred[7152][0, 1] = False
        self.review[7151] = REVIEW_STATES[3]
        scores = evaluate(pred, Reference("series", "sop", refs), self.review)
        self.assertEqual(scores[7131].dice, 1)
        self.assertEqual(scores[7152].dice, 2 / 3)
        self.assertEqual(scores[7101].dice, 0)
        self.assertEqual(sum(score.omission for score in scores.values()), 1)
        self.assertTrue(scores[7132].reference_not_evaluable)
        self.assertTrue(scores[7151].review_not_evaluable)
        self.assertIsNone(scores[7151].dice)
        self.assertIsNone(scores[7132].dice)

    def test_reference_is_bound_to_sop_and_shape(self):
        stack = build_stack("reserved", [example_slice("slice", 42)])
        masks = {code: np.ones(stack.slices[0].shape, dtype=bool) for code in MUSCLES}
        self.assertNotEqual(CASES["development"].parts[0], CASES["evaluation"].parts[0])
        self.assertEqual(find_reference_slice([stack], Reference("reserved", "slice", masks)), (0, 0))
        with self.assertRaisesRegex(DecodeError, "corte de la serie reservada"):
            find_reference_slice([stack], Reference("other series", "slice", masks))
        masks[7131] = self.mask
        with self.assertRaisesRegex(DecodeError, "matriz DICOM"):
            find_reference_slice([stack], Reference("reserved", "slice", masks))

    def test_reference_archive_is_read_only_and_requires_all_labels(self):
        entries = {"series_uid": "series", "sop_uid": "sop"}
        entries.update({f"status_{code}": "out_of_field" for code in MUSCLES})
        entries["status_7131"] = "evaluable"
        entries["mask_7131"] = self.mask
        path = Mock()
        for complete in (True, False):
            with self.subTest(complete=complete):
                with io.BytesIO() as payload:
                    if not complete:
                        del entries["status_7152"]
                    np.savez(payload, **entries)
                    payload.seek(0)
                    path.open.return_value = payload
                    if complete:
                        reference = read_reference(path)
                        np.testing.assert_array_equal(reference.masks[7131], self.mask)
                        self.assertIsNone(reference.masks[7132])
                    else:
                        with self.assertRaises(DecodeError):
                            read_reference(path)
                    path.open.assert_called_with("rb")
