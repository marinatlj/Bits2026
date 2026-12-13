"""Reproduce the supplied adult Dixon reference with the manual thigh masks."""
from __future__ import annotations

import csv
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from .io_dicom import Volume, _itk_to_affine

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "validacion_adultos"
REFERENCE_CSV = "referencia_fraccion_grasa_MyoSegmenTUM.csv"
GROUP_CODES = {"cuádriceps": "QF", "isquiotibiales": "HS", "grácil": "GR", "sartorio": "SA"}
SIDES = {"izq": ("L", "left"), "dcha": ("R", "right")}
CSV_TOLERANCE = 0.050001  # the reference percentages are rounded to one decimal


def load_reference(root: Path) -> dict[tuple[str, int], dict[tuple[str, str], dict]]:
    """Group the CSV rows by subject, stack, muscle group and side."""
    stacks = {}
    with (root / REFERENCE_CSV).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            subject, stack = row["sujeto"], int(row["bloque"])
            group, side = row["grupo"], row["lado"]
            if not re.fullmatch(r"[A-Za-z0-9]+_[0-9]+", subject) or stack < 1:
                raise ValueError(f"Sujeto o bloque inválido en {REFERENCE_CSV}")
            if group not in GROUP_CODES or side not in SIDES:
                raise ValueError(f"Grupo o lado desconocido en {REFERENCE_CSV}")
            rows = stacks.setdefault((subject, stack), {})
            if (group, side) in rows:
                raise ValueError(f"Referencia duplicada para {subject}, bloque {stack}, {group} {side}")
            rows[group, side] = {
                "mean": float(row["FF_media_%"]), "median": float(row["FF_mediana_%"]),
                "voxels": int(row["voxeles"]),
            }
    return stacks


def load_stack(root: Path, subject: str, stack: int, reference: dict[tuple[str, str], dict]) -> dict:
    """Read the aligned percent map and masks, then recalculate the CSV measurements."""
    expected = {(group, side) for group in GROUP_CODES for side in SIDES}
    if set(reference) != expected:
        raise ValueError(f"Faltan grupos o lados en {subject}, bloque {stack}")
    base = root / subject
    series = f"{subject}_FATFRACTION"
    image = nib.load(str(base / "ImageData" / series / f"{series}_stack{stack}.nii"), mmap="r")
    if len(image.shape) != 3:
        raise ValueError(f"El mapa Dixon de {subject}, bloque {stack}, no es tridimensional")
    raw = np.ascontiguousarray(image.get_fdata(dtype=np.float32, caching="unchanged").transpose(2, 1, 0))
    clipped = np.clip(raw, 0, 100)
    labels = np.zeros(raw.shape, dtype=np.uint8)
    entries, rows = [], []
    for label, (group, side) in enumerate(sorted(expected), start=1):
        side_code, anatomy_side = SIDES[side]
        filename = f"{subject}_stack{stack}_{side_code}_{GROUP_CODES[group]}.mha"
        image_mask = sitk.ReadImage(str(base / "SegmentationMasks" / filename))
        if image_mask.GetSize() != image.shape or not np.allclose(
                image.affine, _itk_to_affine(image_mask), atol=1e-3, rtol=0):
            raise ValueError(f"La máscara {filename} no está alineada con el mapa Dixon")
        mask = sitk.GetArrayFromImage(image_mask) > 0
        if not mask.any():
            raise ValueError(f"La máscara {filename} está vacía")
        values = raw[mask]
        if not np.isfinite(values).all():
            raise ValueError(f"El mapa contiene valores no finitos dentro de {filename}")
        values_clipped = clipped[mask]
        mean = float(values_clipped.mean(dtype=np.float64))
        median = float(np.median(values_clipped))
        ref = reference[group, side]
        delta_mean, delta_median = mean - ref["mean"], median - ref["median"]
        counts = mask.sum(axis=(1, 2))
        outliers = int(np.count_nonzero((values < 0) | (values > 100)))
        # Measurements use each manual mask independently, including any overlapping pixels.
        labels[mask] = label
        entries.append({"value": label, "anatomy": group, "side": anatomy_side})
        rows.append({
            "label": label, "group": group, "side": side, "slice": int(counts.argmax()),
            "mean": mean, "median": median, "ref": ref, "voxels": int(values.size),
            "adjusted": outliers, "mean_delta": delta_mean, "median_delta": delta_median,
            "matches_csv": values.size == ref["voxels"]
            and max(abs(delta_mean), abs(delta_median)) <= CSV_TOLERANCE,
        })
    volume = Volume(clipped, tuple(image.header.get_zooms()[:3]), image.affine,
                    name=f"{subject} · bloque {stack}")
    return {"volume": volume, "labels": labels, "entries": entries, "rows": rows}
