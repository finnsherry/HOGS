"""Preprocess Pancreas-CT (TCIA, doi:10.7937/K9/TCIA.2016.tNB1kqBU) into volumes.

Input: the DICOM download in pancreas_ct/<PatientID>/... (e.g. via the IDC / s5cmd download,
or the NBIA Data Retriever with Pancreas-CT-20200910.tcia). Any nesting below the patient
directory works.

Output: fine/<PatientID>.npz, holding `hu` (int16, shape (nz, ny, nx), z inferior ->
superior) and `spacing` ((dz, dy, dx) in mm). Every dimension is cropped at the end to an even
number (for this dataset: the most superior slice of odd-length scans), so the volumes can be
downsampled by 2 exactly with experiments/downsample.py.

fine/ is a symlink to the CTCL project's volumes, so to regenerate the data here, replace it by an
empty directory first (else this overwrites those volumes).
"""

from pathlib import Path

import numpy as np
import pydicom

ROOT = Path(__file__).parent
DICOM_DIR = ROOT / "pancreas_ct"
VOLUME_DIR = ROOT / "fine"


def load_dicom_hu(patient_dir):
    """Return (hu int16 (nz, ny, nx), spacing (dz, dy, dx) mm) for one patient's series."""
    files = sorted(Path(patient_dir).rglob("*.dcm"))
    if not files:
        raise FileNotFoundError(f"No DICOM files under {patient_dir}")
    slices = sorted((pydicom.dcmread(f) for f in files), key=lambda s: float(s.ImagePositionPatient[2]))

    # SliceThickness is empty in this dataset, so take the spacing from the slice positions.
    z = np.array([float(s.ImagePositionPatient[2]) for s in slices])
    dz_all = np.diff(z)
    dz = float(np.median(dz_all))
    if not np.allclose(dz_all, dz, atol=1e-3):
        raise ValueError(f"{patient_dir}: non-uniform slice spacing {np.unique(dz_all)}")

    hu = np.stack([
        s.pixel_array.astype(np.float32) * float(s.RescaleSlope) + float(s.RescaleIntercept)
        for s in slices
    ])
    dy, dx = (float(v) for v in slices[0].PixelSpacing)  # (row, column) spacing
    return np.round(hu).astype(np.int16), (dz, dy, dx)


def crop_to_even(volume):
    nz, ny, nx = (n // 2 * 2 for n in volume.shape)
    return volume[:nz, :ny, :nx]


if __name__ == "__main__":
    VOLUME_DIR.mkdir(exist_ok=True)
    for patient_dir in sorted(p for p in DICOM_DIR.iterdir() if p.is_dir()):
        hu, spacing = load_dicom_hu(patient_dir)
        hu = crop_to_even(hu)
        np.savez_compressed(VOLUME_DIR / f"{patient_dir.name}.npz", hu=hu, spacing=np.array(spacing))
        print(f"{patient_dir.name}: shape={hu.shape} spacing={spacing}", flush=True)
