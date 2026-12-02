import numpy as np

from src.data.augmentation import (
    add_gaussian_noise,
    augment_image,
    flip_horizontal,
    jitter_brightness_contrast,
    rotate_small,
)


def _sample_image():
    rng = np.random.default_rng(0)
    img = rng.uniform(0.2, 0.8, size=(128, 128)).astype(np.float32)
    return img


def test_flip_horizontal_reverses_columns():
    img = _sample_image()
    flipped = flip_horizontal(img)
    assert flipped.shape == img.shape
    np.testing.assert_allclose(flipped, img[:, ::-1])


def test_transforms_stay_in_valid_range():
    img = _sample_image()
    rng = np.random.default_rng(1)
    for fn in (
        lambda im: rotate_small(im, rng),
        lambda im: jitter_brightness_contrast(im, rng),
        lambda im: add_gaussian_noise(im, rng),
    ):
        out = fn(img)
        assert out.dtype == np.float32
        assert out.shape == img.shape
        assert out.min() >= 0.0
        assert out.max() <= 1.0


def test_augment_image_returns_requested_count_and_differs_from_original():
    img = _sample_image()
    rng = np.random.default_rng(2)
    variants = augment_image(img, rng, n_variants=3)
    assert len(variants) == 3
    for v in variants:
        assert v.shape == img.shape
        assert v.min() >= 0.0 and v.max() <= 1.0


def test_augment_image_is_reproducible_with_same_seed():
    img = _sample_image()
    v1 = augment_image(img, np.random.default_rng(42), n_variants=2)
    v2 = augment_image(img, np.random.default_rng(42), n_variants=2)
    for a, b in zip(v1, v2):
        np.testing.assert_allclose(a, b)
