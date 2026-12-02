"""Training-only data augmentation for the educational baseline demo.

Applied strictly after `preprocess_image()` (resize + normalize) and strictly
only to the Training split, never to validation or the held-out Testing
split — augmenting evaluation data would leak near-duplicate samples across
splits and inflate reported metrics dishonestly.

Transforms are simple, label-preserving, and appropriate for a 2D grayscale
MRI slice already cropped/windowed by the source dataset:

- small rotation (does not change which tumor class is visible)
- horizontal flip (brain MRI axial slices are approximately bilaterally
  symmetric in framing, so this is a standard, accepted augmentation for
  this exact Kaggle dataset in the literature)
- brightness/contrast jitter (simulates scanner/windowing variation)
- light Gaussian noise (simulates acquisition noise)

Each call returns NEW augmented variants in addition to the original image;
the caller decides how many extra copies to generate per source image.
"""
import numpy as np
from scipy.ndimage import rotate as ndi_rotate

MAX_ROTATION_DEGREES = 12.0
BRIGHTNESS_JITTER = 0.15
CONTRAST_JITTER = 0.15
NOISE_STD = 0.02


def _clip01(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def rotate_small(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    angle = rng.uniform(-MAX_ROTATION_DEGREES, MAX_ROTATION_DEGREES)
    rotated = ndi_rotate(image, angle, reshape=False, order=1, mode="nearest")
    return _clip01(rotated)


def flip_horizontal(image: np.ndarray) -> np.ndarray:
    return _clip01(np.fliplr(image))


def jitter_brightness_contrast(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    contrast = 1.0 + rng.uniform(-CONTRAST_JITTER, CONTRAST_JITTER)
    brightness = rng.uniform(-BRIGHTNESS_JITTER, BRIGHTNESS_JITTER)
    out = (image - 0.5) * contrast + 0.5 + brightness
    return _clip01(out)


def add_gaussian_noise(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, NOISE_STD, size=image.shape).astype(np.float32)
    return _clip01(image + noise)


def augment_image(image: np.ndarray, rng: np.random.Generator, n_variants: int = 2) -> list[np.ndarray]:
    """Return `n_variants` augmented copies of `image` (original not included).

    Each variant applies a random subset of the transforms above so variants
    differ from each other, not just from the original.
    """
    variants = []
    for _ in range(n_variants):
        out = image
        if rng.random() < 0.5:
            out = flip_horizontal(out)
        if rng.random() < 0.7:
            out = rotate_small(out, rng)
        if rng.random() < 0.7:
            out = jitter_brightness_contrast(out, rng)
        if rng.random() < 0.5:
            out = add_gaussian_noise(out, rng)
        variants.append(out)
    return variants
