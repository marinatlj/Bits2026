"""Read DICOM series into memory (read-only, no copies on disk)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import SimpleITK as sitk


@dataclass
class Volume:
    """A 3-D image held in memory.

    data: float32 array in SimpleITK order (z, y, x).
    affine: 4x4 voxel(i=x, j=y, k=z) -> world RAS (mm) matrix, NIfTI convention.
    """
    data: np.ndarray
    spacing: tuple  # (x, y, z) mm
    affine: np.ndarray
    name: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def n_slices(self) -> int:
        return self.data.shape[0]

    def slice_z_mm(self, k: int) -> float:
        """Real slice position (from DICOM headers) when known, so gaps are not hidden."""
        pos = self.meta.get("positions_mm")
        if pos is not None and len(pos) == self.n_slices:
            return float(pos[k])
        return float((self.affine @ np.array([0, 0, k, 1.0]))[2])


def _itk_to_affine(img: sitk.Image) -> np.ndarray:
    d = np.array(img.GetDirection()).reshape(3, 3)
    s = np.array(img.GetSpacing())
    o = np.array(img.GetOrigin())
    aff = np.eye(4)
    aff[:3, :3] = d * s  # columns scaled by spacing
    aff[:3, 3] = o
    lps2ras = np.diag([-1, -1, 1, 1])
    return lps2ras @ aff


def find_series(root: str) -> list[str]:
    """Return every directory under root that contains a DICOM series."""
    out = []
    for dirpath, _dirs, files in os.walk(root):
        if any(f.lower().endswith(".dcm") for f in files):
            out.append(dirpath)
    return sorted(out)


class SeriesError(ValueError):
    """The folder is not a usable single axial MR series (message in Spanish, for the UI)."""


def validate_series(files: list[str], n_series_in_folder: int = 1) -> dict:
    """Header-only checks before reading pixels (adapted from Marc's prototype series.py).

    Errors (SeriesError): not MR, multi-frame, mixed series, non-axial, inconsistent
    matrix/spacing/orientation, duplicate slice positions.
    Returns positions along the slice normal (ascending, as SimpleITK orders them), the
    spacing to the next slice, a gap flag per slice and human-readable warnings."""
    import pydicom
    if not files:
        raise SeriesError("No se encontraron cortes DICOM.")
    hdrs = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    if any(str(getattr(h, "Modality", "MR")) != "MR" for h in hdrs):
        raise SeriesError("Se necesita una serie de RM (Modality distinto de MR).")
    if any(int(getattr(h, "NumberOfFrames", 1) or 1) != 1 for h in hdrs):
        raise SeriesError("Se necesita una serie con un corte por archivo (multiframe no soportado).")
    if len({str(getattr(h, "SeriesInstanceUID", "")) for h in hdrs}) != 1:
        raise SeriesError("La selección mezcla cortes de varias series.")
    first = hdrs[0]
    ori = np.asarray(first.ImageOrientationPatient, float).reshape(2, 3)
    normal = np.cross(ori[0], ori[1])
    if abs(normal[2]) < 0.95:
        raise SeriesError("La serie debe ser axial.")
    if normal[2] < 0:
        normal = -normal
    shape = (first.Rows, first.Columns)
    spacing = np.asarray(first.PixelSpacing, float)
    pos = []
    for h in hdrs:
        if (h.Rows, h.Columns) != shape or not np.allclose(np.asarray(h.PixelSpacing, float), spacing):
            raise SeriesError("Los cortes de la serie tienen matrices o espaciados distintos.")
        if not np.allclose(np.asarray(h.ImageOrientationPatient, float), ori.ravel(), atol=0.005):
            raise SeriesError("Los cortes de la serie tienen orientaciones distintas.")
        pos.append(float(np.asarray(h.ImagePositionPatient, float) @ normal))
    pos = np.sort(np.array(pos))
    d = np.diff(pos)
    if len(d) and np.any(d < 0.05):
        raise SeriesError("La serie contiene cortes duplicados o varias secuencias en la misma posición.")
    med = float(np.median(d)) if len(d) else 0.0
    gap_after = np.r_[d > 1.5 * med, False] if len(d) else np.array([False])
    warnings = []
    if n_series_in_folder > 1:
        warnings.append(f"La carpeta contiene {n_series_in_folder} series; se analiza solo la primera.")
    for k in np.flatnonzero(gap_after):
        warnings.append(f"Salto de {d[k]:.1f} mm entre los cortes {k} y {k + 1} (espaciado habitual {med:.1f} mm): "
                        "la anatomía intermedia no está cubierta.")
    return {"positions_mm": pos.round(2).tolist(), "spacing_to_next_mm": np.r_[d, np.nan].round(2).tolist(),
            "gap_after": gap_after.tolist(), "median_spacing_mm": round(med, 2), "warnings": warnings,
            "monochrome1": str(getattr(first, "PhotometricInterpretation", "")) == "MONOCHROME1"}


def read_series(path: str) -> Volume:
    reader = sitk.ImageSeriesReader()
    ids = reader.GetGDCMSeriesIDs(path)
    files = list(reader.GetGDCMSeriesFileNames(path, ids[0]) if ids else reader.GetGDCMSeriesFileNames(path))
    check = validate_series(files, n_series_in_folder=len(ids))
    reader.SetFileNames(files)
    img = reader.Execute()
    data = sitk.GetArrayFromImage(img).astype(np.float32)
    if check["monochrome1"]:  # inverted grey scale -> standard MONOCHROME2 look
        data = data.max() + data.min() - data
    meta = {"n_files": len(files), **check}
    try:  # header-only read of the first file for descriptive tags
        import pydicom
        ds = pydicom.dcmread(files[0], stop_before_pixels=True)
        seq = getattr(ds, "ScanningSequence", "")
        meta.update(series_description=str(getattr(ds, "SeriesDescription", "")),
                    modality=str(getattr(ds, "Modality", "")),
                    protocol_name=str(getattr(ds, "ProtocolName", "")),
                    sequence_name=str(getattr(ds, "SequenceName", "")),
                    scan_options=str(getattr(ds, "ScanOptions", "")),
                    image_type=str(getattr(ds, "ImageType", "")),
                    scanning_sequence=[str(x) for x in seq] if isinstance(seq, (list, pydicom.multival.MultiValue)) else [str(seq)],
                    age=str(getattr(ds, "PatientAge", "")), sex=str(getattr(ds, "PatientSex", "")))
    except Exception:
        pass
    return Volume(data=data, spacing=img.GetSpacing(), affine=_itk_to_affine(img),
                  name=os.path.basename(path.rstrip("/\\")), meta=meta)


def to_nifti(vol: Volume, data: np.ndarray | None = None):
    """Build an in-memory nibabel image (array in i, j, k order)."""
    import nibabel as nib
    arr = vol.data if data is None else data
    return nib.Nifti1Image(np.ascontiguousarray(arr.transpose(2, 1, 0)), vol.affine)


def _read_aligned_nifti(path: str, vol: Volume, description: str) -> np.ndarray:
    import nibabel as nib

    if not path.lower().endswith((".nii", ".nii.gz")):
        raise ValueError(f"{description} debe ser un archivo NIfTI (.nii o .nii.gz)")
    try:
        img = nib.load(path, mmap="r")
        if img.shape != vol.data.shape[::-1] or not np.allclose(img.affine, vol.affine, atol=1e-3, rtol=0):
            raise ValueError(f"{description} debe usar la misma cuadrícula que la T1")
        return np.ascontiguousarray(img.get_fdata(dtype=np.float32, caching="unchanged").transpose(2, 1, 0))
    except (OSError, nib.filebasedimages.ImageFileError) as exc:
        raise ValueError(f"No se pudo leer {description.lower()}") from exc


def read_pdff(path: str, vol: Volume, *, in_percent: bool) -> np.ndarray:
    """Read an already registered Dixon PDFF NIfTI as percent in z, y, x order."""
    data = _read_aligned_nifti(path, vol, "El mapa Dixon PDFF")
    maximum = 100 if in_percent else 1
    if not np.isfinite(data).any() or np.any((data < 0) | (data > maximum) | np.isinf(data)):
        raise ValueError("El mapa Dixon PDFF contiene valores incompatibles con la unidad indicada")
    return data if in_percent else data * 100


def read_reference_labels(path: str, vol: Volume) -> np.ndarray:
    """Read the expert-edited muscle labelmap on the native T1 grid."""
    data = _read_aligned_nifti(path, vol, "La máscara revisada")
    if (not np.isfinite(data).all() or np.any((data < 0) | (data > np.iinfo(np.int16).max))
            or np.any(data != np.floor(data))):
        raise ValueError("La máscara revisada debe contener etiquetas enteras no negativas")
    return data.astype(np.int16)
