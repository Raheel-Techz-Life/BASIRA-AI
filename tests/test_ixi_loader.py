import numpy as np
import nibabel as nib

from src.data.ixi_loader import iter_ixi_slices


def _write_synthetic_volume(path, shape=(40, 40, 50), empty_margin=5):
    vol = np.random.rand(*shape).astype(np.float32) * 400 + 50
    vol[:, :, :empty_margin] = 0
    vol[:, :, -empty_margin:] = 0
    nib.save(nib.Nifti1Image(vol, affine=np.eye(4)), str(path))


def test_iter_ixi_slices_yields_grayscale_images(tmp_path):
    _write_synthetic_volume(tmp_path / "IXI001-T1.nii.gz")

    slices = list(iter_ixi_slices(tmp_path, slices_per_volume=3))

    assert len(slices) == 3
    assert all(img.mode == "L" for img in slices)
    assert all(img.size == (40, 40) for img in slices)


def test_iter_ixi_slices_skips_empty_background_only_slices(tmp_path):
    shape = (30, 30, 20)
    vol = np.zeros(shape, dtype=np.float32)  # entirely background
    nib.save(nib.Nifti1Image(vol, affine=np.eye(4)), str(tmp_path / "IXI002-T1.nii.gz"))

    slices = list(iter_ixi_slices(tmp_path, slices_per_volume=3))

    assert slices == []


def test_iter_ixi_slices_skips_non_3d_volumes(tmp_path):
    vol = np.random.rand(10, 10).astype(np.float32)  # 2D, not a valid volume
    nib.save(nib.Nifti1Image(vol, affine=np.eye(4)), str(tmp_path / "bad.nii.gz"))

    slices = list(iter_ixi_slices(tmp_path, slices_per_volume=3))

    assert slices == []
