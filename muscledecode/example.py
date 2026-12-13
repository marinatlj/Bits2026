"""Synthetic session for demonstrating the explanation UI without patient files."""
import numpy as np

from . import analysis
from .io_dicom import Volume
from .labels import LabelTable


def example(*, graded=False):
    rng = np.random.default_rng(42)
    z, y, x = np.indices((24, 152, 300))
    table = LabelTable([
        {"value": i, "region": "thigh", "anatomy": name, "side": side}
        for i, (name, side) in enumerate(
            ((name, side) for name in ("sartorius", "rectus femoris", "vastus lateralis")
             for side in ("right", "left")), start=1)
    ])
    labels = np.zeros(x.shape, dtype=np.uint8)
    image = np.zeros(x.shape, dtype=np.float32)
    for center, direction, offset in ((78, 1, 0), (222, -1, 1)):
        u = (x - center) * direction
        radius = np.hypot(u, y - 76)
        image[radius < 68] = 180
        image[radius < 59] = 85
        image[radius < 13] = 30
        image[radius < 9] = 205
        for label, cx, cy, rx, ry in ((1, 29, 46, 9, 14), (3, 0, 40, 16, 17), (5, -34, 76, 17, 33)):
            area = ((u - cx + z/5) / rx)**2 + ((y - cy) / ry)**2 < 0.75 + 0.22*np.sin(z/8)
            image[area] = 110
            labels[area] = label + offset
    # Synthetic bright focus for demonstrating the matched T1 contrast.
    image[(labels == 6) & (y < 70)] = 180
    image += rng.normal(0, 6, image.shape)
    labels[(labels == 1) & (z == 10)] = 0
    confidence = np.full(x.shape, 0.91, dtype=np.float32)
    agreement = np.full(x.shape, 0.94, dtype=np.float32)
    unstable = (labels == 1) & (z >= 7) & (z <= 17)
    agreement[unstable] = 0.45
    confidence[unstable] = 0.54
    volume = Volume(image, (1, 1, 4), np.diag([-1, -1, 4, 1]))
    seg = {"labels": labels, "confidence": confidence, "tta_agree": agreement}
    regions = analysis.slice_regions(volume, labels, table)
    findings = analysis.muscle_findings(volume, seg, table, regions)
    from .grading import grade_findings
    volume.meta["synthetic"] = True
    summary = None
    if graded:
        summary = grade_findings(volume, seg, findings, [])
    return {"fat_summary": summary, "volume": volume, "seg": seg, "regions": regions, "findings": findings,
            "missing": [], "table": table, "fat": {} if graded else {1: [
                {"slice": 12, "grade": "Ejemplo simulado · grado 2",
                 "basis": "Anotación ficticia para mostrar la trazabilidad del informe."}]}}
