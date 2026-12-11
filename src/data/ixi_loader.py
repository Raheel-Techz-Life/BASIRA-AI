"""Extracts 2D axial slices from IXI (normal-brain-only) NIfTI volumes.

IXI (https://brain-development.org/ixi-dataset/) ships ~600 T1 MRI scans of
healthy volunteers — no tumor cases, no labels, because every subject is
normal by construction. That makes it usable for one *class* only: it can
teach a model what "normal" brain tissue looks like, never what a tumor
looks like. The anomaly detector trained on these features
(src/models/train_anomaly.py) can therefore only ever be a "does this look
unlike the normal brains I've seen" detector, not a tumor classifier in the
supervised sense the Kaggle-trained Random Forest is. This is a real,
structural limitation of using IXI this way, not a bug — stated here and in
docs/limitations.md so nobody overstates what it can do.

NIfTI intensities are raw scanner units, not 8-bit — each slice is
min-max normalized to 0-255 uint8 here (same normalization
`preprocess_image` would apply anyway) before being handed to the existing,
unchanged `preprocess_image` / `extract_features` pipeline, so this feeds
the exact same 12-feature extraction every other part of the project uses.
"""
from pathlib import Path
from typing import Iterator

import nibabel as nib
import numpy as np
from PIL import Image


def _slice_to_uint8_image(slice_2d: np.ndarray) -> Image.Image:
    arr = slice_2d.astype(np.float32)
    min_val, max_val = arr.min(), arr.max()
    if max_val > min_val:
        arr = (arr - min_val) / (max_val - min_val) * 255.0
    else:
        arr = np.zeros_like(arr)
    return Image.fromarray(arr.astype(np.uint8), mode="L")


def iter_ixi_slices(
    ixi_dir: Path,
    slices_per_volume: int = 3,
    min_foreground_fraction: float = 0.03,
) -> Iterator[Image.Image]:
    """Yield grayscale PIL images for representative axial slices of each volume.

    Takes slices from the middle third of the axial (3rd) axis, skipping any
    slice that is almost entirely background (empty top/bottom-of-skull
    slices carry no useful signal and would just add noise to training).
    """
    nii_files = sorted(ixi_dir.glob("*.nii.gz")) + sorted(ixi_dir.glob("*.nii"))
    for nii_path in nii_files:
        try:
            volume = nib.load(str(nii_path)).get_fdata()
        except Exception:  # noqa: BLE001 - skip unreadable/corrupt files, don't crash the whole run
            continue

        if volume.ndim != 3:
            continue

        depth = volume.shape[2]
        lo, hi = int(depth * 0.35), int(depth * 0.65)
        if hi <= lo:
            continue
        candidate_indices = np.linspace(lo, hi - 1, num=slices_per_volume, dtype=int)

        for idx in candidate_indices:
            slice_2d = volume[:, :, idx]
            foreground_fraction = float(np.mean(slice_2d > slice_2d.max() * 0.1)) if slice_2d.max() > 0 else 0.0
            if foreground_fraction < min_foreground_fraction:
                continue
            yield _slice_to_uint8_image(slice_2d)
