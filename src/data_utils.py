import numpy as np
from PIL import Image

from .symmetry.data_utils import (
    load_image_and_mask,
    load_mask_from_coco,
    visualize_alignment,
)


def add_gaussian_noise(
    image_pil: Image.Image,
    sigma: float = 0.05,
) -> Image.Image:
    """Return an RGB copy with Gaussian noise added in normalized pixel space."""
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be a finite non-negative value")

    image_values = np.asarray(image_pil.convert("RGB"), dtype=np.float32) / 255.0
    noise = np.random.default_rng().normal(
        loc=0.0,
        scale=sigma,
        size=image_values.shape,
    )
    noisy_values = np.clip(image_values + noise, 0.0, 1.0)
    return Image.fromarray((noisy_values * 255).round().astype(np.uint8))


__all__ = [
    "add_gaussian_noise",
    "load_image_and_mask",
    "load_mask_from_coco",
    "visualize_alignment",
]
