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


def read_series(path: str) -> Volume:
    reader = sitk.ImageSeriesReader()
    ids = reader.GetGDCMSeriesIDs(path)
    files = reader.GetGDCMSeriesFileNames(path, ids[0]) if ids else reader.GetGDCMSeriesFileNames(path)
    reader.SetFileNames(files)
    img = reader.Execute()
    data = sitk.GetArrayFromImage(img).astype(np.float32)
    meta = {"n_files": len(files)}
    try:  # header-only read of the first file for descriptive tags
        import pydicom
        ds = pydicom.dcmread(files[0], stop_before_pixels=True)
        meta.update(series_description=str(getattr(ds, "SeriesDescription", "")),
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
