"""Batch execution for semantic-region attribution and calibration."""

import csv
import json
import logging
from collections.abc import Iterable, Mapping
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import numpy as np
import torch
from PIL import Image

from .attribution import _load_clip, _resolve_region_ids
from .mask_similarity import (
    calibrate_coefficients,
    predict_mask_similarity,
    quadratic_difference,
)
from .matrix import compute_directional_matrix
from .symmetry.data_utils import load_image_and_mask, load_mask_from_coco


LOGGER = logging.getLogger(__name__)
CSV_COLUMNS = (
    "image_id",
    "image_path",
    "status",
    "error_message",
    "time_seconds",
    "region_ids",
    "directional_matrix",
    "asymmetry_score",
    "mse_order1",
    "mse_order2",
    "mse_order3",
    "calibration_intercept",
    "coefficient_region_ids",
    "calibrated_phi",
    "calibrated_matrix",
)


def _load_batch_item(
    record: Mapping[str, Any],
) -> tuple[Image.Image, np.ndarray, str, Path]:
    image_path = Path(record["image_path"])
    mask_path = Path(record["mask_path"])
    caption = str(record["caption"])

    if mask_path.suffix.lower() == ".json":
        with Image.open(image_path) as source_image:
            source_image_size = source_image.size
        image, _ = load_image_and_mask(image_path, None, target_size=224)
        mask, _ = load_mask_from_coco(
            mask_path,
            image_size=(224, 224),
            source_image_size=source_image_size,
        )
    else:
        image, mask = load_image_and_mask(
            image_path,
            mask_path,
            target_size=224,
        )

    return image, np.asarray(mask), caption, image_path


def run_batch(
    records: Iterable[Mapping[str, Any]],
    output_csv: str | Path,
    *,
    device: str | None = None,
    save_every: int = 10,
) -> dict[str, int]:
    """Run semantic attribution and orders 1-3 calibration for each image record.

    Each record must provide ``image_path``, ``mask_path`` and ``caption``.
    COCO JSON masks and raster masks are supported. Rows are flushed to the
    output CSV every ``save_every`` records and at the end of the batch.
    """
    if save_every <= 0:
        raise ValueError("save_every must be a positive integer")

    device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, processor = _load_clip(device_name)

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"processed": 0, "succeeded": 0, "failed": 0}

    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()

        for record_number, record in enumerate(records, start=1):
            started_at = perf_counter()
            image_id = ""
            image_path_value = ""
            row: dict[str, Any] = {
                "image_id": image_id,
                "image_path": image_path_value,
                "status": "error",
                "error_message": "",
                "time_seconds": 0.0,
                "region_ids": "",
                "directional_matrix": "",
                "asymmetry_score": "",
                "mse_order1": "",
                "mse_order2": "",
                "mse_order3": "",
                "calibration_intercept": "",
                "coefficient_region_ids": "",
                "calibrated_phi": "",
                "calibrated_matrix": "",
            }

            try:
                image_id = str(record.get("image_id", ""))
                image_path_value = str(record.get("image_path", ""))
                row["image_id"] = image_id
                row["image_path"] = image_path_value
                image, mask, caption, image_path = _load_batch_item(record)
                region_ids = _resolve_region_ids(mask)
                if not region_ids:
                    raise ValueError("mask contains no non-background regions")

                directional_matrix = compute_directional_matrix(
                    image,
                    caption,
                    mask,
                    device=device_name,
                    region_ids=region_ids,
                    method="inpaint",
                    model=model,
                    processor=processor,
                )
                coefficient_region_ids = _resolve_region_ids(
                    mask,
                    region_ids=region_ids,
                    include_background=True,
                )
                similarity_cache: dict[tuple[int, ...], float] = {}
                calibration_fits: dict[
                    int,
                    tuple[
                        float,
                        np.ndarray,
                        np.ndarray,
                        dict[tuple[int, int, int], float] | None,
                    ],
                ] = {}
                mse_by_order: dict[int, float] = {}
                for max_order in (1, 2, 3):
                    fit = calibrate_coefficients(
                        image,
                        caption,
                        mask,
                        device=device_name,
                        max_order=max_order,
                        region_ids=region_ids,
                        method="inpaint",
                        model=model,
                        processor=processor,
                        similarity_cache=similarity_cache,
                    )
                    if max_order == 3:
                        (
                            intercept,
                            phi,
                            pair_matrix,
                            triple_coefficients,
                        ) = cast(
                            tuple[
                                float,
                                np.ndarray,
                                np.ndarray,
                                dict[tuple[int, int, int], float],
                            ],
                            fit,
                        )
                    else:
                        intercept, phi, pair_matrix = cast(
                            tuple[float, np.ndarray, np.ndarray],
                            fit,
                        )
                        triple_coefficients = None
                    calibration_fits[max_order] = (
                        intercept,
                        phi,
                        pair_matrix,
                        triple_coefficients,
                    )
                    squared_errors = [
                        quadratic_difference(
                            observed_similarity,
                            predict_mask_similarity(
                                phi,
                                pair_matrix,
                                visible_regions,
                                phi_0=intercept,
                                max_order=max_order,
                                triple_coefficients=triple_coefficients,
                                coefficient_region_ids=coefficient_region_ids,
                            ),
                        )
                        for visible_regions, observed_similarity
                        in similarity_cache.items()
                    ]
                    mse_by_order[max_order] = float(np.mean(squared_errors))

                (
                    intercept,
                    calibrated_phi,
                    calibrated_matrix,
                    _,
                ) = calibration_fits[2]
                directional_array = np.asarray(directional_matrix, dtype=np.float64)
                asymmetry_denominator = 2.0 * float(
                    np.abs(directional_array).sum()
                )
                asymmetry_score = (
                    float(np.abs(directional_array - directional_array.T).sum())
                    / asymmetry_denominator
                    if asymmetry_denominator > 0.0
                    else 0.0
                )

                row.update(
                    {
                        "image_id": image_id or image_path.stem,
                        "image_path": str(image_path),
                        "status": "success",
                        "region_ids": json.dumps(region_ids),
                        "directional_matrix": json.dumps(
                            directional_array.tolist(),
                            separators=(",", ":"),
                        ),
                        "asymmetry_score": asymmetry_score,
                        "mse_order1": mse_by_order[1],
                        "mse_order2": mse_by_order[2],
                        "mse_order3": mse_by_order[3],
                        "calibration_intercept": intercept,
                        "coefficient_region_ids": json.dumps(
                            coefficient_region_ids
                        ),
                        "calibrated_phi": json.dumps(
                            np.asarray(calibrated_phi).tolist(),
                            separators=(",", ":"),
                        ),
                        "calibrated_matrix": json.dumps(
                            np.asarray(calibrated_matrix).tolist(),
                            separators=(",", ":"),
                        ),
                    }
                )
                counts["succeeded"] += 1
            except Exception as error:
                row["error_message"] = f"{type(error).__name__}: {error}"
                LOGGER.exception(
                    "Batch processing failed for image %s",
                    image_path_value or image_id or record_number,
                )
                counts["failed"] += 1
            finally:
                row["time_seconds"] = round(perf_counter() - started_at, 6)

            writer.writerow(row)
            counts["processed"] += 1
            if record_number % save_every == 0:
                output_file.flush()

        output_file.flush()

    return counts
