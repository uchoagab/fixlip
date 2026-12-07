from collections.abc import Sequence
from itertools import combinations
import random
from typing import Mapping, Union

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .attribution import _get_clip_resources, _resolve_region_ids
from .perturbation import inpaint


def compute_mask_similarity(
    image_pil: Image.Image,
    text: str,
    mask_array: np.ndarray,
    visible_regions: Sequence[int],
    device: Union[str, torch.device] = "cpu",
    method: str = "inpaint",
    *,
    model: CLIPModel | None = None,
    processor: CLIPProcessor | None = None,
) -> float:
    """Return CLIP similarity after perturbing hidden regions, preserving background."""
    if method not in {"inpaint", "zero", "mean"}:
        raise ValueError("method must be 'inpaint', 'zero', or 'mean'")
    device_name = str(device)
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device '{device_name}', but CUDA is unavailable")

    image = image_pil.convert("RGB")
    mask = np.asarray(mask_array)
    if mask.ndim != 2:
        raise ValueError("mask_array must be a two-dimensional numpy array")
    if mask.shape != (image.height, image.width):
        raise ValueError(
            "mask_array dimensions must match the image dimensions "
            f"({image.height}x{image.width})"
        )

    selected_region_ids = tuple(int(region_id) for region_id in visible_regions)
    unavailable_ids = set(selected_region_ids).difference(
        int(region_id) for region_id in np.unique(mask)
    )
    if unavailable_ids:
        raise ValueError(
            f"visible_regions contains IDs absent from mask_array: "
            f"{sorted(unavailable_ids)}"
        )
    visible_mask = (mask == 0) | np.isin(mask, selected_region_ids)
    masked_pixels = np.asarray(image).copy()
    hidden_pixels = ~visible_mask
    if method == "inpaint":
        masked_pixels = inpaint(masked_pixels, hidden_pixels)
    elif method == "zero":
        masked_pixels[hidden_pixels] = 0
    elif np.any(hidden_pixels):
        mean_fill = np.mean(masked_pixels, axis=(0, 1)).astype(np.uint8)
        masked_pixels[hidden_pixels] = mean_fill
    masked_image = Image.fromarray(masked_pixels)

    clip_model, clip_processor = _get_clip_resources(
        device_name,
        model=model,
        processor=processor,
    )
    inputs = clip_processor(images=masked_image, text=text, return_tensors="pt")
    inputs = {name: value.to(device_name) for name, value in inputs.items()}

    with torch.inference_mode():
        outputs = clip_model(**inputs)
        similarity = outputs.logits_per_image[0, 0] / clip_model.logit_scale.exp()

    return float(similarity.item())


def predict_mask_similarity(
    phi_base: np.ndarray,
    M: np.ndarray,
    visible_regions: Sequence[int],
    phi_0: float = 0.0,
    max_order: int = 2,
    triple_coefficients: Mapping[tuple[int, int, int], float] | None = None,
    coefficient_region_ids: Sequence[int] | None = None,
) -> float:
    """Predict mask similarity using fitted terms up to interaction order three."""
    if max_order not in (1, 2, 3):
        raise ValueError("max_order must be 1, 2, or 3")

    phi = np.asarray(phi_base, dtype=np.float64)
    matrix = np.asarray(M, dtype=np.float64)
    if phi.ndim != 1:
        raise ValueError("phi_base must be a one-dimensional array")
    if matrix.shape != (phi.size, phi.size):
        raise ValueError("M must be a square matrix matching the size of phi_base")

    region_ids = tuple(dict.fromkeys(int(region_id) for region_id in visible_regions))
    fitted_region_ids = (
        tuple(int(region_id) for region_id in coefficient_region_ids)
        if coefficient_region_ids is not None
        else tuple(range(1, phi.size + 1))
    )
    if len(fitted_region_ids) != phi.size:
        raise ValueError(
            "coefficient_region_ids must have one ID for each fitted coefficient"
        )
    if len(set(fitted_region_ids)) != len(fitted_region_ids):
        raise ValueError("coefficient_region_ids must not contain duplicates")
    coefficient_indices = {
        region_id: index for index, region_id in enumerate(fitted_region_ids)
    }
    missing_ids = set(region_ids).difference(coefficient_indices)
    if missing_ids:
        raise ValueError(
            f"visible region IDs have no fitted coefficients: {sorted(missing_ids)}"
        )

    indices = np.asarray(
        [coefficient_indices[region_id] for region_id in region_ids],
        dtype=int,
    )
    regional_sum = float(phi[indices].sum()) if indices.size else 0.0
    prediction = float(phi_0 + regional_sum)

    if max_order >= 2 and indices.size:
        prediction += float(matrix[np.ix_(indices, indices)].sum())

    if max_order >= 3:
        if triple_coefficients is None and len(region_ids) >= 3:
            raise ValueError("triple_coefficients are required when max_order is 3")
        if triple_coefficients is not None:
            prediction += sum(
                float(triple_coefficients.get(triple, 0.0))
                for triple in combinations(sorted(region_ids), 3)
            )

    return float(prediction)


def quadratic_difference(v_real: float, v_pred: float) -> float:
    """Return the squared difference between real and predicted mask similarity."""
    return float((v_real - v_pred) ** 2)


def calibrate_coefficients(
    image_pil: Image.Image,
    text: str,
    mask_array: np.ndarray,
    n_regioes: int | None = None,
    device: Union[str, torch.device] = "cpu",
    max_order: int = 2,
    *,
    region_ids: Sequence[int] | None = None,
    method: str = "inpaint",
    model: CLIPModel | None = None,
    processor: CLIPProcessor | None = None,
    similarity_cache: dict[tuple[int, ...], float] | None = None,
) -> (
    tuple[float, np.ndarray, np.ndarray]
    | tuple[float, np.ndarray, np.ndarray, dict[tuple[int, int, int], float]]
):
    """Fit CLIP scores up to third-order interactions.

    Background region 0 is included as a fitted player when present in the mask.
    Returned effects and matrix rows follow (0, *region_ids) when background is
    present, and follow region_ids otherwise.
    For max_order 1 or 2, return (intercept, regional effects, pair matrix).
    For max_order 3, append a mapping of unordered region triples to effects.
    A per-image similarity_cache can reuse measured coalition values across fits.
    """
    if n_regioes is not None and n_regioes < 0:
        raise ValueError("n_regioes must be non-negative")
    if max_order not in (1, 2, 3):
        raise ValueError("max_order must be 1, 2, or 3")

    mask = np.asarray(mask_array)
    if mask.ndim != 2:
        raise ValueError("mask_array must be a two-dimensional numpy array")
    if mask.shape != (image_pil.height, image_pil.width):
        raise ValueError(
            "mask_array dimensions must match the image dimensions "
            f"({image_pil.height}x{image_pil.width})"
        )

    requested_region_ids = _resolve_region_ids(
        mask,
        n_regioes,
        region_ids,
    )
    object_region_ids = tuple(
        region_id for region_id in requested_region_ids if region_id != 0
    )
    if not object_region_ids:
        raise ValueError("mask_array must contain at least one non-background region")
    player_region_ids = _resolve_region_ids(
        mask,
        region_ids=requested_region_ids,
        include_background=True,
    )

    region_subsets = {
        order: tuple(combinations(player_region_ids, order))
        for order in range(1, max_order + 1)
    }
    if len(object_region_ids) > 6:
        sample_size = min(30, (1 << len(player_region_ids)) - 1)
        rng = random.Random(0)
        sampled_subsets: list[tuple[int, ...]] = []
        seen_subsets: set[tuple[int, ...]] = set()
        while len(sampled_subsets) < sample_size:
            subset = tuple(
                region_id
                for region_id in player_region_ids
                if rng.getrandbits(1)
            )
            if subset and subset not in seen_subsets:
                sampled_subsets.append(subset)
                seen_subsets.add(subset)
        visible_subsets = sampled_subsets
    else:
        visible_subsets = [
            subset
            for subset_size in range(1, len(player_region_ids) + 1)
            for subset in combinations(player_region_ids, subset_size)
        ]
    visible_subsets.insert(0, ())

    region_columns = (
        {
            region_id: index + 1
            for index, region_id in enumerate(player_region_ids)
        }
        if max_order >= 1
        else {}
    )
    pair_offset = 1 + len(region_columns)
    pair_columns = (
        {
            pair: pair_offset + index
            for index, pair in enumerate(region_subsets.get(2, ()))
        }
        if max_order >= 2
        else {}
    )
    triple_offset = pair_offset + len(pair_columns)
    triple_columns = (
        {
            triple: triple_offset + index
            for index, triple in enumerate(region_subsets.get(3, ()))
        }
        if max_order >= 3
        else {}
    )
    n_features = 1 + len(region_columns) + len(pair_columns) + len(triple_columns)
    design_matrix = np.zeros(
        (len(visible_subsets), n_features),
        dtype=np.float64,
    )
    target_values = np.empty(len(visible_subsets), dtype=np.float64)

    for row_index, visible_regions in enumerate(visible_subsets):
        design_matrix[row_index, 0] = 1.0
        for region_id in visible_regions:
            design_matrix[row_index, region_columns[region_id]] = 1.0
        for pair in combinations(visible_regions, 2):
            if pair in pair_columns:
                design_matrix[row_index, pair_columns[pair]] = 1.0
        for triple in combinations(visible_regions, 3):
            if triple in triple_columns:
                design_matrix[row_index, triple_columns[triple]] = 1.0
        subset_key = tuple(visible_regions)
        if similarity_cache is not None and subset_key in similarity_cache:
            target_values[row_index] = similarity_cache[subset_key]
        else:
            target_value = compute_mask_similarity(
                image_pil,
                text,
                mask,
                visible_regions,
                device=device,
                method=method,
                model=model,
                processor=processor,
            )
            target_values[row_index] = target_value
            if similarity_cache is not None:
                similarity_cache[subset_key] = target_value

    coefficients, _, _, _ = np.linalg.lstsq(
        design_matrix,
        target_values,
        rcond=None,
    )
    intercept = float(coefficients[0])
    phi = coefficients[1:pair_offset].copy()
    pair_matrix = np.zeros(
        (len(player_region_ids), len(player_region_ids)),
        dtype=np.float64,
    )
    region_indices = {
        region_id: index for index, region_id in enumerate(player_region_ids)
    }
    for (region_a, region_b), column in pair_columns.items():
        coefficient = coefficients[column] / 2.0
        index_a = region_indices[region_a]
        index_b = region_indices[region_b]
        pair_matrix[index_a, index_b] = coefficient
        pair_matrix[index_b, index_a] = coefficient

    if max_order == 3:
        triple_effects = {
            triple: float(coefficients[column])
            for triple, column in triple_columns.items()
        }
        return intercept, phi, pair_matrix, triple_effects

    return intercept, phi, pair_matrix
