import numpy as np
from PIL import Image


def inpaint(
    image: np.ndarray,
    mask: np.ndarray,
    method: str = "telea",
    dilate_px: int = 5,
    radius: int = 7,
) -> np.ndarray:
    """Fill a masked image region using OpenCV inpainting."""
    import cv2
    from scipy import ndimage

    image_array = np.asarray(image)
    mask_array = np.asarray(mask, dtype=bool)
    if image_array.ndim != 3 or image_array.shape[2] != 3:
        raise ValueError("image must be an RGB array")
    if image_array.dtype != np.uint8:
        raise ValueError("image must use uint8 pixel values")
    if mask_array.shape != image_array.shape[:2]:
        raise ValueError("mask dimensions must match the image")
    if method not in {"telea", "ns"}:
        raise ValueError("method must be 'telea' or 'ns'")
    if dilate_px < 0:
        raise ValueError("dilate_px must be non-negative")
    if radius <= 0:
        raise ValueError("radius must be positive")

    inpaint_mask = (
        ndimage.binary_dilation(mask_array, iterations=dilate_px)
        if dilate_px
        else mask_array
    )
    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    return cv2.inpaint(
        image_array,
        inpaint_mask.astype(np.uint8) * 255,
        radius,
        flag,
    )


def perturbar_regiao(
    image_pil: Image.Image,
    mask_array: np.ndarray,
    region_id: int,
    method: str = "inpaint",
) -> Image.Image:
    """Perturb a region using inpainting, black fill, or global-mean fill."""
    if method not in {"inpaint", "zero", "mean"}:
        raise ValueError("method must be 'inpaint', 'zero', or 'mean'")

    mask = np.asarray(mask_array)
    if mask.ndim != 2:
        raise ValueError("mask_array must be a two-dimensional numpy array")

    image = image_pil.convert("RGB")
    if mask.shape != (image.height, image.width):
        raise ValueError(
            "mask_array dimensions must match the image dimensions "
            f"({image.height}x{image.width})"
        )

    perturbed = np.asarray(image).copy()
    region_pixels = mask == region_id

    if method == "inpaint":
        perturbed = inpaint(perturbed, region_pixels)
    elif method == "zero":
        fill = np.array([0, 0, 0], dtype=np.uint8)
        perturbed[region_pixels] = fill
    else:
        fill = np.mean(perturbed, axis=(0, 1)).astype(np.uint8)
        perturbed[region_pixels] = fill
    return Image.fromarray(perturbed, mode="RGB")


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    dummy_image = Image.fromarray(
        np.full((224, 224, 3), 180, dtype=np.uint8),
        mode="RGB",
    )
    dummy_mask = np.zeros((224, 224), dtype=np.int32)
    dummy_mask[56:168, 56:168] = 1

    perturbed = perturbar_regiao(dummy_image, dummy_mask, region_id=1, method="zero")

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(dummy_image)
    axes[0].set_title("Original")
    axes[0].axis("off")
    axes[1].imshow(perturbed)
    axes[1].set_title("Region 1 perturbed")
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig("perturbation_test.png", dpi=150, bbox_inches="tight")
    print("Saved perturbation_test.png")
