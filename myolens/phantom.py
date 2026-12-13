"""Synthetic bilateral thigh phantom, generated in RAM (no patient data).

Adapted from Marc's prototype (rama `marc`, Muscle_Decode/prototype/phantom.py): same invented
anatomy, signal model and deliberate 12 mm gap, but returned directly as a Volume plus a
reference label map in MuscleMap label values, so it can be used for public demos (the
hackathon rules require synthetic images in slides/repos) and for automated tests.

Reference muscles: rectus femoris, vastus lateralis and sartorius, both sides. The right
vastus lateralis gets brighter towards proximal and the left rectus femoris peaks
mid-thigh (simulated fatty infiltration), as in Marc's version.
"""
from __future__ import annotations

import numpy as np

from .io_dicom import Volume

SLICES = 24
GAP_AFTER = 14  # 4 mm spacing, but 12 mm between slices 14 and 15
# Marc's label -> (anatomy, side)
REFERENCE = {1: ("rectus femoris", "right"), 2: ("vastus lateralis", "right"), 3: ("sartorius", "right"),
             4: ("rectus femoris", "left"), 5: ("vastus lateralis", "left"), 6: ("sartorius", "left")}


def _ellipse(x, y, cx, cy, rx, ry, angle=0):
    u = (x - cx) * np.cos(angle) + (y - cy) * np.sin(angle)
    v = -(x - cx) * np.sin(angle) + (y - cy) * np.cos(angle)
    return (u / rx) ** 2 + (v / ry) ** 2 < 1


def make_phantom(table=None, seed: int = 26):
    """Return (Volume, reference) — reference uses MuscleMap values if a LabelTable is given,
    otherwise Marc's 1..6 labels. Columns grow towards the patient's left (radiological view),
    rows towards posterior, slices from distal (0) to proximal."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((132, 224), dtype=np.float32)
    imgs, refs, z_mm = [], [], []
    for index in range(SLICES):
        t = index / (SLICES - 1)
        signal = rng.normal(9, 2, x.shape)
        labels = np.zeros(x.shape, dtype=np.int32)
        anatomy_scale = 0.91 + 0.12 * np.sin(t * np.pi * 0.85)
        for side, center in enumerate((59, 165)):  # 0 = patient right (image left)
            u = (x - center) * (-1 if side else 1) / anatomy_scale
            v = (y - 63 - 3 * t) / anatomy_scale
            outer = _ellipse(u, v, 0, 0, 49, 53, -0.07)
            fascia = _ellipse(u, v, -1, 0, 43, 46, -0.07)
            signal[outer] = rng.normal(870, 34, outer.sum())
            signal[fascia] = rng.normal(289, 24, fascia.sum())
            anatomy = [
                (1, -3 + 2 * t, -28, 12, 12, -0.35),
                (2, -25, -5 - 2 * t, 14, 26, -0.23),
                (3, 21 - 5 * t, -27 + 8 * t, 5.3, 11, -0.67),
                (0, 24, -4, 12, 18, -0.6),
                (0, 2, -12, 12, 12, 0.3),
                (0, 3, 24, 14, 16, -0.5),
                (0, 24, 18, 12, 13, 0.5),
                (0, -20, 23, 12, 15, 0.56),
                (0, 13, 12, 9, 7, 0.3),
            ]
            for label, cx, cy, rx, ry, angle in reversed(anatomy):
                rim = _ellipse(u, v, cx, cy, rx * 1.04, ry * 1.04, angle) & fascia
                muscle = _ellipse(u, v, cx, cy, rx, ry, angle) & fascia
                signal[rim] = 435 + rng.normal(0, 22, rim.sum())
                signal[muscle] = 305 + label * 8 + rng.normal(0, 21, muscle.sum())
                if label:
                    labels[muscle] = label + side * 3
                    strands = np.sin(u * 1.2 + v * 0.28 + t * 1.6) + rng.normal(0, 0.67, x.shape)
                    if (side, label) == (0, 2):
                        bright = muscle & (strands > 1.5 - t * 1.8)
                        signal[bright] = rng.normal(800, 32, bright.sum())
                    elif (side, label) == (1, 1):
                        bright = muscle & (strands > 1.75 - 1.15 * np.sin(t * np.pi))
                        signal[bright] = rng.normal(770, 36, bright.sum())
            cortex = _ellipse(u, v, -5, 1 + t * 2, 9, 10)
            marrow = _ellipse(u, v, -5, 1 + t * 2, 6, 7)
            signal[cortex], signal[marrow] = 95, 750
            labels[cortex] = 0
        imgs.append(np.clip(signal, 0, 1023).astype(np.float32))
        refs.append(labels)
        z_mm.append(index * 4 + (8 if index > GAP_AFTER else 0))
    data = np.stack(imgs)
    ref = np.stack(refs)
    if table is not None:
        out = np.zeros_like(ref)
        for k, (anat, side) in REFERENCE.items():
            out[ref == k] = table.values_for(anat, side)[0]
        ref = out
    # RAS affine: column -> patient left (-x), row -> posterior (-y), slice -> superior (+z, 4 mm)
    affine = np.diag([-1.0, -1.0, 4.0, 1.0])
    gap_after = [k == GAP_AFTER for k in range(SLICES)]
    d = np.diff(z_mm)
    meta = {"synthetic": True, "series_description": "Fantoma sintético de muslo (sin datos de pacientes)",
            "age": "sintético", "positions_mm": [float(z) for z in z_mm],
            "spacing_to_next_mm": [float(v) for v in d] + [float("nan")], "gap_after": gap_after,
            "median_spacing_mm": 4.0,
            "warnings": [f"Salto de 12.0 mm entre los cortes {GAP_AFTER} y {GAP_AFTER + 1} "
                         "(espaciado habitual 4.0 mm): la anatomía intermedia no está cubierta."]}
    vol = Volume(data=data, spacing=(1.0, 1.0, 4.0), affine=affine, name="fantoma_sintetico", meta=meta)
    return vol, ref
