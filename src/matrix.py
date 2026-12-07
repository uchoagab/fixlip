from typing import Union

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .attribution import _resolve_region_ids, calcular_phi_base
from .perturbation import perturbar_regiao


def compute_directional_matrix(
    image_pil: Image.Image,
    text: str,
    mask_array: np.ndarray,
    n_regioes: int | None = None,
    device: Union[str, torch.device] = "cpu",
    *,
    region_ids: tuple[int, ...] | list[int] | None = None,
    method: str = "inpaint",
    model: CLIPModel | None = None,
    processor: CLIPProcessor | None = None,
) -> np.ndarray:
    """Compute directional effects in the order of the selected object region IDs."""
    if n_regioes is not None and n_regioes < 0:
        raise ValueError("n_regioes must be non-negative")

    mask = np.asarray(mask_array)
    if mask.ndim != 2:
        raise ValueError("mask_array must be a two-dimensional numpy array")
    selected_region_ids = _resolve_region_ids(
        mask,
        n_regioes,
        region_ids,
    )
    if 0 in selected_region_ids:
        raise ValueError("Background region 0 cannot be perturbed")

    phi_base = calcular_phi_base(
        image_pil,
        text,
        mask,
        device=device,
        region_ids=selected_region_ids,
        model=model,
        processor=processor,
    )
    directional_matrix = np.zeros(
        (len(selected_region_ids), len(selected_region_ids)),
        dtype=np.float32,
    )

    for column, region_id in enumerate(selected_region_ids):
        image_perturbed = perturbar_regiao(
            image_pil,
            mask,
            region_id=region_id,
            method=method,
        )
        phi_perturbed = calcular_phi_base(
            image_perturbed,
            text,
            mask,
            device=device,
            region_ids=selected_region_ids,
            model=model,
            processor=processor,
        )
        directional_matrix[:, column] = phi_base - phi_perturbed

    return directional_matrix
