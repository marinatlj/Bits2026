"""Read classic MR slices and keep their original DICOM pixel geometry."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


class DecodeError(Exception):
    """An error whose message is safe to show in the viewer or terminal."""


CASES = {
    "development": Path("tk2", "MR TRAT1 TSE muslo"),
    "evaluation": Path("tpm3", "MR t1_tse_TRA_448-2"),
}
MR_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.4"
ENHANCED_MR_STORAGE = "1.2.840.10008.5.1.4.1.1.4.1"
HEADER_TAGS = [
    "SOPClassUID", "SeriesInstanceUID", "SOPInstanceUID", "FrameOfReferenceUID",
    "ImageOrientationPatient", "ImagePositionPatient", "PixelSpacing",
    "SliceThickness", "Rows", "Columns", "NumberOfFrames", "AnatomicalOrientationType",
]


@dataclass(frozen=True)
class Slice:
    path: Path
    uid: str
    frame_uid: str
    shape: tuple[int, int]
    origin: np.ndarray
    col_direction: np.ndarray
    row_direction: np.ndarray
    spacing: tuple[float, float]
    thickness: float

    @classmethod
    def from_header(cls, path, header):
        if (header.SOPClassUID != MR_IMAGE_STORAGE
                or int(header.get("NumberOfFrames", 1)) != 1
                or header.get("AnatomicalOrientationType", "BIPED") != "BIPED"):
            raise DecodeError("Se necesita una serie RM DICOM clásica de cortes individuales.")
        try:
            origin = np.asarray(header.ImagePositionPatient, dtype=float)
            directions = np.asarray(header.ImageOrientationPatient, dtype=float)
            spacing = tuple(map(float, header.PixelSpacing))
            shape = int(header.Rows), int(header.Columns)
            thickness = float(header.get("SliceThickness") or 0)
            uid = str(header.SOPInstanceUID)
        except (AttributeError, TypeError, ValueError):
            raise DecodeError("Faltan datos de posición, orientación o escala DICOM.") from None
        if (origin.shape != (3,) or directions.shape != (6,) or len(spacing) != 2
                or not np.isfinite(np.r_[origin, directions, spacing, thickness]).all()
                or min(spacing) <= 0 or min(shape) < 2 or not uid):
            raise DecodeError("La geometría DICOM es inválida.")
        col, row = directions[:3], directions[3:]
        basis = np.stack((col, row))
        if not np.allclose(basis @ basis.T, np.eye(2), atol=1e-4):
            raise DecodeError("La orientación DICOM contiene ejes incompatibles.")
        return cls(path, uid, str(header.get("FrameOfReferenceUID", "")), shape,
                   origin, col, row, spacing, thickness)

    def affine_ras(self, step):
        # Input tensor axes are column, row, slice. DICOM coordinates are LPS.
        lps = np.eye(4)
        lps[:3, 0] = self.col_direction * self.spacing[1]
        lps[:3, 1] = self.row_direction * self.spacing[0]
        lps[:3, 2] = np.cross(self.col_direction, self.row_direction) * step
        lps[:3, 3] = self.origin
        return np.diag([-1, -1, 1, 1]) @ lps

    def left_coordinate(self, mask):
        rows, cols = np.nonzero(mask)
        return (self.origin[0]
                + self.col_direction[0] * self.spacing[1] * cols.mean()
                + self.row_direction[0] * self.spacing[0] * rows.mean())

    def edge_labels(self):
        def direction(vector):
            letters = (("Izq.", "Der."), ("Post.", "Ant."), ("Sup.", "Inf."))
            axes = np.argsort(-np.abs(vector))
            return "/".join(letters[i][int(vector[i] < 0)] for i in axes
                            if abs(vector[i]) >= 0.35)

        return tuple(map(direction, (-self.col_direction, self.col_direction,
                                     -self.row_direction, self.row_direction)))


@dataclass(frozen=True)
class Stack:
    uid: str
    slices: tuple[Slice, ...]
    positions: np.ndarray

    @property
    def midpoint(self):
        center = (self.positions[0] + self.positions[-1]) / 2
        return int(np.argmin(abs(self.positions - center)))

    @property
    def step(self):
        if len(self.positions) == 1:
            return self.slices[0].thickness if self.slices[0].thickness > 0 else 1.0
        return float(np.median(np.diff(self.positions)))


def build_stack(uid, slices):
    first = slices[0]
    normal = np.cross(first.col_direction, first.row_direction)
    if abs(normal[2]) < np.cos(np.deg2rad(20)):
        raise DecodeError("La serie queda fuera del plano axial admitido (20°).")
    if normal[2] < 0:
        normal = -normal
    for slc in slices:
        if (slc.shape != first.shape or slc.frame_uid != first.frame_uid
                or not np.allclose(slc.spacing, first.spacing, atol=1e-4)
                or not np.allclose(slc.col_direction, first.col_direction, atol=1e-4)
                or not np.allclose(slc.row_direction, first.row_direction, atol=1e-4)):
            raise DecodeError("La serie mezcla geometrías. Elegid una serie homogénea.")
    ordered = tuple(sorted(slices, key=lambda slc: slc.origin @ normal))
    positions = np.array([slc.origin @ normal for slc in ordered])
    if len({slc.uid for slc in ordered}) != len(ordered) or np.any(np.diff(positions) < 0.01):
        raise DecodeError("La serie contiene cortes repetidos en la misma posición.")
    return Stack(uid, ordered, positions)


def series_folder(cases_root, mode, development_series_dir=None):
    if development_series_dir is not None:
        if mode != "development":
            raise DecodeError("La ruta directa de la serie solo se admite en desarrollo.")
        return development_series_dir.resolve()
    root = cases_root.resolve()
    folder = root / CASES[mode]
    if folder.resolve() != folder:
        raise DecodeError("La carpeta de la serie configurada no está disponible.")
    return folder


def discover(cases_root, mode, development_series_dir=None):
    from pydicom import dcmread
    from pydicom.errors import InvalidDicomError

    folder = series_folder(cases_root, mode, development_series_dir)
    if not folder.is_dir():
        raise DecodeError("La carpeta de la serie configurada no está disponible.")
    groups = {}
    invalid = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            with path.open("rb") as source:
                header = dcmread(source, stop_before_pixels=True, specific_tags=HEADER_TAGS)
        except InvalidDicomError:
            if path.suffix.lower() == ".dcm":
                raise DecodeError("Hay un archivo DICOM que no se pudo leer.") from None
            continue
        if header.get("SOPClassUID") not in (MR_IMAGE_STORAGE, ENHANCED_MR_STORAGE):
            continue
        uid = str(header.get("SeriesInstanceUID", ""))
        if not uid:
            raise DecodeError("Un DICOM de RM no tiene identificador de serie.")
        try:
            groups.setdefault(uid, []).append(Slice.from_header(path, header))
        except DecodeError as error:
            invalid[uid] = str(error)
    stacks = []
    for uid, slices in groups.items():
        if uid not in invalid:
            try:
                stacks.append(build_stack(uid, slices))
            except DecodeError as error:
                invalid[uid] = str(error)
    if not stacks:
        detail = next(iter(invalid.values()), "No se encontraron series DICOM de RM.")
        raise DecodeError(detail)
    return stacks, len(invalid)


def read_pixels(slc):
    from pydicom import dcmread
    from pydicom.pixels import apply_modality_lut

    try:
        with slc.path.open("rb") as source:
            dicom = dcmread(source)
        if dicom.get("BurnedInAnnotation") == "YES":
            raise DecodeError("DICOM marcado con texto incrustado. Avisad a la organización.")
        if str(dicom.SOPInstanceUID) != slc.uid:
            raise DecodeError("El corte ha cambiado desde la lectura de la serie.")
        raw = dicom.pixel_array
        pixels = np.asarray(apply_modality_lut(raw, dicom), dtype=np.float32)
        valid = np.isfinite(pixels)
        if "PixelPaddingValue" in dicom:
            padding = dicom.PixelPaddingValue
            low, high = sorted((padding, dicom.get("PixelPaddingRangeLimit", padding)))
            valid &= (raw < low) | (raw > high)
        if pixels.shape != slc.shape or not valid.any():
            raise DecodeError("El corte no contiene una imagen monocroma con la geometría esperada.")
        if dicom.PhotometricInterpretation == "MONOCHROME1":
            lo, hi = pixels[valid].min(), pixels[valid].max()
            pixels = lo + hi - pixels
        image = np.where(valid, pixels, 0).astype(np.float32, copy=False)
        levels = np.percentile(pixels[valid], (1, 99))
        preview = np.clip((image - levels[0]) / max(levels[1] - levels[0], 1e-6), 0, 1)
        preview[~valid] = 0
        return image, (preview * 255).astype(np.uint8)
    except DecodeError:
        raise
    except (OSError, ValueError, RuntimeError, NotImplementedError, AttributeError):
        raise DecodeError("No se pudieron decodificar los píxeles. Comprobad el DICOM y su códec.") from None
