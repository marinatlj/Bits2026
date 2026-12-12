"""Exploratory fatty infiltration grading on conventional axial T1 images."""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
from scipy import ndimage

from .analysis import CONF_OK, TTA_OK
from .io_dicom import Volume

SCALE = "Mercuri modificado (estimación T1)"
GRADE_NAMES = ("relativamente conservado", "leve", "moderado", "intenso", "casi completo")
PRESERVED_MAX_PCT = 2.0
NEAR_COMPLETE_MIN_PCT = 95.0
MIN_SLICE_COVERAGE = 0.70
MIN_REFERENCE_PIXELS = 30
REFERENCE_RIM_MM = (1.5, 8.0)
MAX_HOLE_FRACTION = 0.25
MAX_UNSUPPORTED_FRACTION = 0.05
MIN_NEIGHBOR_OVERLAP = 0.90
THRESHOLD_SENSITIVITY = 0.05
_CONNECTED_2D = np.ones((3, 3), dtype=bool)

_INCOMPATIBLE_SEQUENCE = re.compile(
    r"\b(?:t2\w*|stir\w*|flair\w*|pd(?:ff|fs|w)?|dixon\w*|opposed|"
    r"dwi\w*|adc\w*|diffusion\w*|locali[sz]er\w*|scout|survey|t1[ -]*map\w*|"
    r"water[ _-]*only|fat[ _-]*only|fat[ _-]*(?:sat\w*|sup\w*)|"
    r"fatsat\w*|dark[ _-]*fat|fs|spair|spir|tirm)\b",
    re.IGNORECASE,
)


def _grade(percent: float) -> int:
    if percent <= PRESERVED_MAX_PCT:
        return 0
    if percent < 30:
        return 1
    if percent <= 60:
        return 2
    if percent < NEAR_COMPLETE_MIN_PCT:
        return 3
    return 4


def _series_issue(vol: Volume) -> str | None:
    normal = vol.affine[:3, 2]
    if abs(normal[2]) < 0.9 * np.linalg.norm(normal) or not np.any(normal):
        return "la serie no es axial"
    sequence = " ".join(str(vol.meta.get(key, "")) for key in
                        ("series_description", "sequence_name", "scan_options", "image_type")).replace("_", " ")
    if vol.meta.get("modality") not in (None, "", "MR") or _INCOMPATIBLE_SEQUENCE.search(sequence):
        return "se requiere una RM T1 convencional sin supresión grasa"
    # Protocol names can describe several acquisitions. Use the protocol only
    # as a fallback when the series-level metadata does not identify a T1.
    protocol = str(vol.meta.get("protocol_name", "")).replace("_", " ")
    if not re.search(r"\bt1\w*", sequence, re.IGNORECASE) and _INCOMPATIBLE_SEQUENCE.search(protocol):
        return "se requiere una RM T1 convencional sin supresión grasa"
    if not vol.meta.get("synthetic") and "t1" not in (sequence + " " + protocol).lower():
        return "los metadatos no confirman la ponderación T1"
    return None


def _slice_threshold(image: np.ndarray, labels: np.ndarray, reliable_muscle: np.ndarray,
                     spacing_yx: tuple[float, float]) -> tuple[float, float] | None:
    finite = np.isfinite(image)
    if finite.sum() < MIN_REFERENCE_PIXELS:
        return None
    low, high = map(float, np.percentile(image[finite], (2, 98)))
    if high <= low:
        return None
    foreground = finite & (image > low + 0.12 * (high - low))
    body = ndimage.binary_fill_holes(foreground)
    depth = ndimage.distance_transform_edt(np.pad(body, 1), sampling=spacing_yx)[1:-1, 1:-1]
    near_skin = (depth >= REFERENCE_RIM_MM[0]) & (depth <= REFERENCE_RIM_MM[1])
    y = np.arange(image.shape[0])
    x = np.arange(image.shape[1])
    fov_y = np.minimum(y + 1, image.shape[0] - y) * spacing_yx[0]
    fov_x = np.minimum(x + 1, image.shape[1] - x) * spacing_yx[1]
    near_skin &= depth < np.minimum(fov_y[:, None], fov_x[None, :])
    peripheral = image[near_skin & foreground & (labels == 0)]
    muscle = image[reliable_muscle & foreground]
    if min(peripheral.size, muscle.size) < MIN_REFERENCE_PIXELS:
        return None

    # Use the lower-intensity part of the muscle pool so bright inclusions do not
    # set the lean reference. The exterior rim provides the bright reference.
    lean_low, lean = map(float, np.percentile(muscle, (10, 35)))
    fat = float(np.percentile(peripheral, 80))
    contrast = fat - lean
    if contrast < max(0.20 * (high - low), 2 * (lean - lean_low)):
        return None
    return lean + 0.5 * contrast, THRESHOLD_SENSITIVITY * contrast


def _enclosed_pixels(labels: np.ndarray, k: int, label: int, mask: np.ndarray, box: tuple[slice, slice],
                     slices: set[int]) -> tuple[np.ndarray | None, bool]:
    """Return background pixels enclosed by this muscle and backed by adjacent contours."""
    local = mask[box]
    holes = ndimage.binary_fill_holes(local, structure=_CONNECTED_2D) & ~local
    if not holes.any():
        return None, False

    components, _ = ndimage.label(holes, structure=_CONNECTED_2D)
    candidates = []
    for component, bounds in enumerate(ndimage.find_objects(components), start=1):
        footprint = components[bounds] == component
        if np.any(labels[k][box][bounds][footprint] != 0):
            continue
        candidates.append((bounds, footprint))
    size = sum(np.count_nonzero(footprint) for _, footprint in candidates)
    if not size:
        return None, False
    proposed_area = local.sum() + size
    if size > MAX_HOLE_FRACTION * proposed_area:
        return None, True
    neighbors = [neighbor for neighbor in (k - 1, k + 1) if neighbor in slices]
    if not neighbors:
        return None, bool(size >= MAX_UNSUPPORTED_FRACTION * proposed_area)
    supported = [ndimage.binary_fill_holes(labels[neighbor] == label, structure=_CONNECTED_2D)[box]
                 for neighbor in neighbors]
    added = np.zeros_like(local)
    unsupported = 0
    for bounds, footprint in candidates:
        if any(support[bounds][footprint].mean() < MIN_NEIGHBOR_OVERLAP for support in supported):
            unsupported += np.count_nonzero(footprint)
        else:
            added[bounds] |= footprint
    if unsupported >= MAX_UNSUPPORTED_FRACTION * proposed_area:
        return None, True
    y, x = np.nonzero(added)
    if not y.size:
        return None, False
    return ((y + box[0].start) * mask.shape[1] + x + box[1].start).astype(np.int32), False


def _measure_slice(image: np.ndarray, mask: np.ndarray, area: int, k: int,
                   calibration: tuple[float, float] | None, added: np.ndarray | None = None) -> dict | None:
    if calibration is None:
        return None
    samples = image[mask]
    samples = samples[np.isfinite(samples)]
    if samples.size < 0.95 * area:
        return None
    threshold, delta = calibration
    bright = int(np.count_nonzero(samples >= threshold))
    # Perturb the contour by one pixel to detect peripheral signal dependence.
    core = image[ndimage.binary_erosion(mask)]
    core = core[np.isfinite(core)]
    return {
        "slice": k, "threshold": threshold, "pixels": int(samples.size), "bright_pixels": bright,
        "bright_pct": 100 * bright / samples.size,
        "core_pixels": int(core.size), "core_bright": int(np.count_nonzero(core >= threshold)),
        "low_count": int(np.count_nonzero(samples >= threshold + delta)),
        "high_count": int(np.count_nonzero(samples >= threshold - delta)),
        "recovered_pixels": int(np.isfinite(image.flat[added]).sum()) if added is not None else 0,
        "added": added,
    }


def _empty_estimate(reason: str | None) -> dict:
    return {"grade": None, "bright_pct": None, "reason": reason, "evidence_slice": None, "evidence": [],
            "grade_range": None, "recovered_pixels": 0}


def _estimate(rows: list[dict], expected: int, min_slices: int, *, rejected_holes: bool = False) -> dict:
    pixels = sum(row["pixels"] for row in rows)
    if len(rows) < min_slices or pixels < MIN_SLICE_COVERAGE * expected:
        reason = ("huecos demasiado grandes o sin respaldo en cortes vecinos" if rejected_holes
                  else "contraste o cobertura insuficientes en los cortes útiles")
        return _empty_estimate(f"{reason} ({len(rows)} cortes útiles, {pixels/max(1,expected):.0%} de píxeles cubiertos)")
    percent = 100 * sum(row["bright_pixels"] for row in rows) / pixels
    best = min(rows, key=lambda row: (abs(row["bright_pct"] - percent), -row["pixels"]))
    low_grade = _grade(100 * sum(row["low_count"] for row in rows) / pixels)
    high_grade = _grade(100 * sum(row["high_count"] for row in rows) / pixels)
    grade = _grade(percent)
    core_n = sum(r["core_pixels"] for r in rows)
    core_pct = 100 * sum(r["core_bright"] for r in rows) / core_n if core_n else None
    flags = []
    if low_grade != high_grade:
        flags.append("el grado cambia al variar el umbral")
    if core_pct is None:
        flags.append("sin interior para verificar el contorno")
    elif _grade(core_pct) != grade:
        flags.append("el grado cambia al retirar un píxel del borde")
    bright = sum(r["bright_pixels"] for r in rows)
    influential = [r["slice"] for r in rows if pixels > r["pixels"] and
                   _grade(100*(bright-r["bright_pixels"])/(pixels-r["pixels"])) != grade]
    if influential:
        flags.append("el grado depende de un corte individual")
    return {
        "sensitivity": flags, "influential": influential, "core_pct": core_pct,
        "coverage": pixels/max(1,expected), "grade": grade, "bright_pct": percent, "reason": None,
        "evidence_slice": best["slice"], "evidence": rows, "grade_range": (low_grade, high_grade),
        "recovered_pixels": sum(row["recovered_pixels"] for row in rows),
    }


def grade_findings(vol: Volume, seg: dict, findings: list[dict], missing: list[dict],
                   pdff: np.ndarray | None = None) -> None:
    """Attach grades and their supporting slices to the segmentation findings in memory."""
    issue = _series_issue(vol)
    labels = seg["labels"]
    automatic = seg["confidence"] is not None
    if pdff is not None and pdff.shape != labels.shape:
        raise ValueError("El mapa PDFF debe estar alineado con la serie T1")
    by_slice = defaultdict(list)
    eligible = {}
    for finding in findings:
        if finding["is_bone"]:
            continue
        reason = issue
        if reason is None and finding["status"] != "identificado":
            reason = "contorno muscular no fiable"
        slices = finding["slices"]
        if reason is None and len(slices) < MIN_SLICE_COVERAGE * (slices[-1] - slices[0] + 1):
            reason = "el contorno tiene demasiados cortes intermedios sin segmentar"
        finding["fat_infiltration"] = _unassessable(reason, automatic=automatic)
        if reason is None:
            label = finding["label"]
            eligible[label] = finding
            for k in slices:
                by_slice[k].append(label)

    for finding in missing:
        finding["fat_infiltration"] = _unassessable("músculo no detectado", automatic=automatic)

    original_rows = defaultdict(list)
    original_pixels = defaultdict(int)
    assessed = defaultdict(list)
    quantitative = defaultdict(list)
    expected_pixels = defaultdict(int)
    excluded_holes = defaultdict(list)
    slice_sets = {label: set(finding["slices"]) for label, finding in eligible.items()}
    gaps = vol.meta.get("gap_after", [])
    for k, values in by_slice.items():
        image, lab = vol.data[k], labels[k]
        reliable = np.isin(lab, values)
        if automatic:
            reliable &= (seg["confidence"][k] >= CONF_OK) & (seg["tta_agree"][k] >= TTA_OK)
        calibration = _slice_threshold(image, lab, reliable, vol.spacing[:2][::-1])
        bounds = ndimage.find_objects(lab) if automatic else None
        for label in values:
            mask = lab == label
            total = int(mask.sum())
            original_pixels[label] += total
            expected_pixels[label] += total
            if mask[[0, -1], :].any() or mask[:, [0, -1]].any():
                continue
            # A small uncertain island must not determine a muscle's T1 grade.
            if automatic:
                local_conf = seg["confidence"][k][mask].mean(dtype=np.float64)
                local_agree = seg["tta_agree"][k][mask].mean(dtype=np.float64)
                if not (local_conf >= CONF_OK and local_agree >= TTA_OK):
                    continue
            original = _measure_slice(image, mask, total, k, calibration)
            if automatic and original is not None:
                original_rows[label].append(original)
            added, uncertain = (None, False) if bounds is None else _enclosed_pixels(
                labels, k, label, mask, bounds[label - 1],
                {j for j in slice_sets[label] if abs(j-k) == 1
                 and not (min(j,k) < len(gaps) and gaps[min(j,k)])})
            if uncertain:
                excluded_holes[label].append(k)
                continue
            if added is not None:
                mask.flat[added] = True
                expected_pixels[label] += len(added)
                total += len(added)
            if pdff is not None:
                fractions = pdff[k][mask]
                valid = np.isfinite(fractions) & (fractions >= 0) & (fractions <= 100)
                fractions = fractions[valid]
                if fractions.size >= 0.95 * total:
                    quantitative[label].append({
                        "slice": k, "pixels": int(fractions.size), "pct": float(fractions.mean(dtype=np.float64)),
                        "added": added,
                    })
            measured = original if added is None else _measure_slice(image, mask, total, k, calibration, added)
            if measured is not None:
                assessed[label].append(measured)

    min_slices = min(2, vol.n_slices)
    for label, finding in eligible.items():
        result = finding["fat_infiltration"]
        result["excluded_hole_slices"] = len(excluded_holes[label])
        result["excluded_hole_indices"] = excluded_holes[label]
        if automatic:
            original = _estimate(original_rows[label], original_pixels[label], min_slices)
            result["before"] = original
            result["original_pct"] = original["bright_pct"]
        result.update(_estimate(assessed[label], expected_pixels[label], min_slices,
                                rejected_holes=bool(excluded_holes[label])))
        if automatic and result["grade"] is not None and result["recovered_pixels"] and original["grade"] != result["grade"]:
            result["sensitivity"].append("la corrección del contorno modifica la estimación")
        if pdff is not None:
            rows = quantitative[label]
            valid_pixels = sum(row["pixels"] for row in rows)
            if (len(rows) >= min_slices
                    and valid_pixels >= MIN_SLICE_COVERAGE * expected_pixels[label]):
                pdff_pct = sum(row["pct"] * row["pixels"] for row in rows) / valid_pixels
                best = min(rows, key=lambda row: (abs(row["pct"] - pdff_pct), -row["pixels"]))
                result["pdff"] = {"pct": pdff_pct, "evidence_slice": best["slice"], "evidence": rows}


def _unassessable(reason: str | None, *, automatic: bool) -> dict:
    return {**_empty_estimate(reason), "before": _empty_estimate(reason) if automatic else None,
            "original_pct": None, "pdff": None, "excluded_hole_slices": 0, "excluded_hole_indices": []}


def compare_expert_grades(findings: list[dict], reference: dict[int, int], *, before: bool = False) -> dict:
    """Compare one series using the MuscleMap label (one label per structure and side)."""
    grades = {}
    for finding in findings:
        estimate = finding.get("fat_infiltration")
        if before and estimate is not None:
            estimate = estimate["before"]
        if estimate is not None:
            grades[finding["label"]] = estimate["grade"]
    differences = [abs(grades[label] - expert) for label, expert in reference.items()
                   if grades.get(label) is not None]
    return {
        "reference": len(reference), "compared": len(differences),
        "unassessable": len(reference) - len(differences),
        "exact": differences.count(0), "within_one": sum(diff <= 1 for diff in differences),
    }
