"""Score the fixed expert slice in memory, with an explicit reference per side."""

from dataclasses import dataclass

import numpy as np

from .dicom import DecodeError
from .segmentation import MUSCLES, REVIEW_STATES


@dataclass(frozen=True)
class Reference:
    series_uid: str
    slice_uid: str
    masks: dict[int, np.ndarray | None]


@dataclass(frozen=True)
class Score:
    dice: float | None
    omission: bool
    reference_not_evaluable: bool
    review_not_evaluable: bool


def read_reference(path):
    try:
        with path.open("rb") as source, np.load(source, allow_pickle=False) as archive:
            series_uid = archive["series_uid"].item()
            slice_uid = archive["sop_uid"].item()
            if not all(isinstance(uid, str) and uid for uid in (series_uid, slice_uid)):
                raise ValueError
            masks = {}
            for code in MUSCLES:
                status = archive[f"status_{code}"].item()
                if status in ("out_of_field", "uncertain"):
                    if f"mask_{code}" in archive:
                        raise ValueError
                    masks[code] = None
                elif status == "evaluable":
                    mask = archive[f"mask_{code}"]
                    if (mask.ndim != 2 or mask.dtype.kind not in "bui"
                            or not np.isin(mask, (0, 1)).all() or not mask.any()):
                        raise ValueError
                    masks[code] = mask.astype(bool)
                else:
                    raise ValueError
    except Exception:
        raise DecodeError("La referencia experta no se pudo leer o está incompleta. Revisad su formato.") from None
    return Reference(series_uid, slice_uid, masks)


def find_reference_slice(stacks, reference):
    for series_index, stack in enumerate(stacks):
        if stack.uid != reference.series_uid:
            continue
        for slice_index, slc in enumerate(stack.slices):
            if slc.uid == reference.slice_uid:
                if any(mask is not None and mask.shape != slc.shape for mask in reference.masks.values()):
                    raise DecodeError("Las máscaras expertas no coinciden con la matriz DICOM original.")
                return series_index, slice_index
    raise DecodeError("La referencia no coincide con un corte de la serie reservada.")


def evaluate(prediction, reference, review):
    scores = {}
    for code in MUSCLES:
        predicted, expected = prediction[code], reference.masks[code]
        if review[code] not in REVIEW_STATES[1:]:
            raise DecodeError("Completad la revisión de los seis músculos y lados.")
        abstained = review[code] in REVIEW_STATES[2:]
        if expected is not None and expected.shape != predicted.shape:
            raise DecodeError("Las máscaras experta y propuesta no coinciden con el mismo corte.")
        omission = expected is not None and not predicted.any()
        dice = None
        if expected is not None and not abstained:
            dice = 2 * np.count_nonzero(expected & predicted) / (expected.sum() + predicted.sum())
        scores[code] = Score(dice, omission, expected is None, abstained)
    return scores
