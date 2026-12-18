"""Preprocess Pancreas-CT (TCIA, doi:10.7937/K9/TCIA.2016.tNB1kqBU) into volumes and body masks.

Input: the DICOM download in pancreas_ct/<PatientID>/... (e.g. via the IDC / s5cmd download,
or the NBIA Data Retriever with Pancreas-CT-20200910.tcia). Any nesting below the patient
directory works.

Output:
  fine/<PatientID>.npz   `hu` (int16, shape (nz, ny, nx), z inferior -> superior) and `spacing`
                         ((dz, dy, dx) in mm). Every dimension is cropped at the end to an even
                         number (for this dataset: the most superior slice of odd-length scans), so
                         the volumes can be downsampled by 2 exactly with experiments/downsample.py.
  masks/<PatientID>.npz  `mask` (bool, same shape as `hu`): the body, without the patient table
                         and other thin structures, see `body_mask`. experiments/downsample.py sets
                         everything outside it to air before downsampling.
"""

from pathlib import Path

import numpy as np
import pydicom
from scipy import ndimage

ROOT = Path(__file__).parent
DICOM_DIR = ROOT / "pancreas_ct"
VOLUME_DIR = ROOT / "fine"
MASK_DIR = ROOT / "masks"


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


def disk(radius):
    r = np.arange(-radius, radius + 1)
    return r[:, None] ** 2 + r[None, :] ** 2 <= radius ** 2


def body_mask(hu, spacing, threshold=-500.0, open_mm=5.0, keep_fraction=0.02):
    """The body in hu (nz, ny, nx) with voxel spacing (dz, dy, dx) (mm), as a bool array:
      1. threshold at `threshold` HU;
      2. open each axial slice with a disk of radius `open_mm`, which erases the table's thin shell
         and any thin bridges between it and the body;
      3. keep the 3D connected components holding at least `keep_fraction` of the largest one's
         voxels (so separated arms survive, small table remnants do not);
      4. grow them back by the opening radius plus one voxel, within the thresholded voxels, to
         restore the skin the opening shaved off;
      5. fill holes in each axial slice, so lungs and bowel gas are inside.
    """
    above = hu > threshold
    radius = max(1, int(round(open_mm / min(spacing[1:]))))
    opened = np.stack([ndimage.binary_opening(s, disk(radius)) for s in above])

    labels, n = ndimage.label(opened)
    if n == 0:
        return np.zeros_like(above)
    sizes = np.bincount(labels.ravel())[1:]
    keep = np.flatnonzero(sizes >= keep_fraction * sizes.max()) + 1
    kept = np.isin(labels, keep)

    grow = disk(radius + 1)
    mask = np.stack([ndimage.binary_dilation(k, grow) & a for k, a in zip(kept, above)])
    return np.stack([ndimage.binary_fill_holes(s) for s in mask])


if __name__ == "__main__":
    VOLUME_DIR.mkdir(exist_ok=True)
    MASK_DIR.mkdir(exist_ok=True)
    for patient_dir in sorted(p for p in DICOM_DIR.iterdir() if p.is_dir()):
        hu, spacing = load_dicom_hu(patient_dir)
        hu = crop_to_even(hu)
        mask = body_mask(hu, spacing)
        np.savez_compressed(VOLUME_DIR / f"{patient_dir.name}.npz", hu=hu, spacing=np.array(spacing))
        np.savez_compressed(MASK_DIR / f"{patient_dir.name}.npz", mask=mask)
        print(f"{patient_dir.name}: shape={hu.shape} spacing={spacing}, {mask.mean():.1%} of voxels in the body",
              flush=True)
