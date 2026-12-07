"""Build a 50-image sample paired with PartImageNet++ part annotations."""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
import re
import shutil
from typing import Any

from PIL import Image


IMAGENET_DATASET_ID = "ILSVRC/imagenet-1k"
PART_DATASET_ID = "lixiao20/PartImageNetPP"
SHARD_COUNT = 294
TARGET_PAIRS = 50
PROGRESS_INTERVAL = 5_000
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_ROOT = PROJECT_ROOT / "data" / "sample_50"
IMAGE_DIR = SAMPLE_ROOT / "images"
MASK_DIR = SAMPLE_ROOT / "masks"
JSON_DIR = SAMPLE_ROOT / "json"
CAPTIONS_PATH = SAMPLE_ROOT / "captions.csv"
LOGGER = logging.getLogger(__name__)
CLASS_ID_PATTERN = re.compile(r"^(n\d{8})", re.IGNORECASE)
DUPLICATED_SUFFIX_PATTERN = re.compile(
    r"^(n\d{8}_\d+)_(n\d{8})(\.[^.]+)$",
    re.IGNORECASE,
)


def _normalized_filename(filename: str) -> str:
    """Return a basename with a repeated trailing class ID removed."""
    basename = Path(filename.replace("\\", "/")).name
    duplicate = DUPLICATED_SUFFIX_PATTERN.fullmatch(basename)
    if duplicate is not None:
        prefix_class = CLASS_ID_PATTERN.match(duplicate.group(1))
        if (
            prefix_class is not None
            and prefix_class.group(1).casefold() == duplicate.group(2).casefold()
        ):
            basename = f"{duplicate.group(1)}{duplicate.group(3)}"
    return basename


def _download_repo_file(filename: str, destination: Path) -> Path:
    from huggingface_hub import hf_hub_download

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        return destination

    cached_path = Path(
        hf_hub_download(
            repo_id=PART_DATASET_ID,
            filename=filename,
            repo_type="dataset",
        )
    )
    if cached_path.resolve() != destination.resolve():
        shutil.copy2(cached_path, destination)
    return destination


def _load_category_names() -> dict[str, str]:
    category_path = _download_repo_file(
        "category_name.json",
        JSON_DIR / "category_name.json",
    )
    with category_path.open("r", encoding="utf-8") as category_file:
        category_entries = json.load(category_file)

    category_names: dict[str, str] = {}
    for entry in category_entries:
        class_id = Path(str(entry.get("file name", ""))).stem.lower()
        class_name = entry.get("object name")
        if class_id and class_name:
            category_names[class_id] = str(class_name).replace("_", " ")
    if not category_names:
        raise ValueError(f"No class names found in {category_path}")
    return category_names


def _load_category_annotation(
    class_id: str,
    cache: dict[str, tuple[dict[str, Any], dict[str, dict[str, Any]]] | None],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]] | None:
    if class_id in cache:
        return cache[class_id]

    from huggingface_hub.errors import EntryNotFoundError

    annotation_path = JSON_DIR / f"{class_id}.json"
    try:
        annotation_path = _download_repo_file(
            f"json/{class_id}.json",
            annotation_path,
        )
    except EntryNotFoundError:
        LOGGER.info("No PartImageNet++ annotation file for %s; skipping its images", class_id)
        cache[class_id] = None
        return None

    with annotation_path.open("r", encoding="utf-8") as annotation_file:
        annotation_data = json.load(annotation_file)
    if not isinstance(annotation_data, dict):
        raise ValueError(f"Annotation file for {class_id} is not a COCO object")

    images_by_filename: dict[str, dict[str, Any]] = {}
    for image_info in annotation_data.get("images", []):
        if not isinstance(image_info, dict) or not image_info.get("file_name"):
            continue
        key = _normalized_filename(str(image_info["file_name"])).casefold()
        images_by_filename.setdefault(key, image_info)
    cached_annotation = (annotation_data, images_by_filename)
    cache[class_id] = cached_annotation
    return cached_annotation


def _original_filename(record: Mapping[str, Any]) -> str:
    image_value = record.get("image")
    if isinstance(image_value, Mapping):
        image_path = image_value.get("path")
        if isinstance(image_path, str) and image_path:
            return Path(image_path.replace("\\", "/")).name
    for field in ("file_name", "filename", "image_path", "path"):
        value = record.get(field)
        if isinstance(value, str) and value:
            return Path(value.replace("\\", "/")).name
    raise ValueError("ImageNet parquet row has no original image filename")


def _decode_image(record: Mapping[str, Any]) -> Image.Image:
    image_value = record.get("image")
    if isinstance(image_value, Image.Image):
        return image_value.convert("RGB")
    if isinstance(image_value, Mapping):
        image_bytes = image_value.get("bytes")
        if image_bytes:
            with Image.open(BytesIO(image_bytes)) as source_image:
                return source_image.convert("RGB")
        image_path = image_value.get("path")
        if isinstance(image_path, str) and Path(image_path).is_file():
            with Image.open(image_path) as source_image:
                return source_image.convert("RGB")
    if isinstance(image_value, (bytes, bytearray)):
        with Image.open(BytesIO(image_value)) as source_image:
            return source_image.convert("RGB")
    raise ValueError("ImageNet parquet row has no decodable image data")


def _make_image_annotation(
    annotation_data: dict[str, Any],
    image_info: dict[str, Any],
    saved_name: str,
) -> dict[str, Any] | None:
    source_image_id = image_info.get("id")
    annotations = [
        dict(annotation)
        for annotation in annotation_data.get("annotations", [])
        if annotation.get("image_id") == source_image_id
    ]
    if not annotations:
        return None

    for annotation_id, annotation in enumerate(annotations, start=1):
        annotation["id"] = annotation_id
        annotation["image_id"] = 1

    return {
        "images": [
            {
                "id": 1,
                "width": image_info["width"],
                "height": image_info["height"],
                "file_name": saved_name,
            }
        ],
        "categories": annotation_data.get("categories", []),
        "annotations": annotations,
    }


def _load_imagenet_shard(shard_index: int) -> Any:
    import datasets

    shard_filename = (
        f"data/train-{shard_index:05d}-of-{SHARD_COUNT:05d}.parquet"
    )
    shard_uri = (
        f"hf://datasets/{IMAGENET_DATASET_ID}@main/{shard_filename}"
    )
    stream = datasets.load_dataset(
        "parquet",
        data_files={"train": shard_uri},
        split="train",
        streaming=True,
        token=True,
    )
    if "image" not in stream.features:
        raise ValueError(f"ImageNet shard {shard_filename} has no image column")
    return stream.cast_column("image", datasets.Image(decode=False))


def _save_pair(
    record: Mapping[str, Any],
    image_info: dict[str, Any],
    annotation_data: dict[str, Any],
    image_filename: str,
) -> None:
    image = _decode_image(record)
    expected_size = (int(image_info["width"]), int(image_info["height"]))
    if image.size != expected_size:
        raise ValueError(
            f"Image size {image.size} does not match annotation size {expected_size}"
        )

    per_image_annotation = _make_image_annotation(
        annotation_data,
        image_info,
        image_filename,
    )
    if per_image_annotation is None:
        raise ValueError("Matched PartImageNet++ image has no part annotations")

    image_path = IMAGE_DIR / image_filename
    mask_path = MASK_DIR / f"{Path(image_filename).stem}.json"
    temporary_image = image_path.with_name(f".{image_path.name}.tmp")
    temporary_mask = mask_path.with_name(f".{mask_path.name}.tmp")
    try:
        image.save(temporary_image, format="JPEG")
        with temporary_mask.open("w", encoding="utf-8") as mask_file:
            json.dump(per_image_annotation, mask_file)
        temporary_image.replace(image_path)
        temporary_mask.replace(mask_path)
    finally:
        temporary_image.unlink(missing_ok=True)
        temporary_mask.unlink(missing_ok=True)


def build_dataset() -> int:
    """Scan ImageNet shards and save exactly 50 image/mask pairs if available."""
    for directory in (IMAGE_DIR, MASK_DIR, JSON_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    category_names = _load_category_names()
    annotation_cache: dict[
        str, tuple[dict[str, Any], dict[str, dict[str, Any]]] | None
    ] = {}
    captions: list[dict[str, str]] = []
    saved_names: set[str] = set()
    scanned = 0

    for shard_index in range(SHARD_COUNT):
        if len(captions) == TARGET_PAIRS:
            break
        print(f"Scanning ImageNet shard {shard_index + 1}/{SHARD_COUNT}.")
        shard_stream = _load_imagenet_shard(shard_index)
        for record in shard_stream:
            scanned += 1
            if scanned % PROGRESS_INTERVAL == 0:
                print(f"Scanned {scanned} images; found {len(captions)}/{TARGET_PAIRS}.")

            try:
                original_name = _original_filename(record)
            except (TypeError, ValueError) as error:
                LOGGER.warning("Skipping ImageNet row %d: %s", scanned, error)
                continue

            class_match = CLASS_ID_PATTERN.match(original_name)
            if class_match is None:
                LOGGER.warning(
                    "Skipping ImageNet row %d with unrecognized filename %s",
                    scanned,
                    original_name,
                )
                continue
            class_id = class_match.group(1).lower()
            class_name = category_names.get(class_id)
            if class_name is None:
                LOGGER.warning("No class name for %s; skipping %s", class_id, original_name)
                continue

            cached_annotation = _load_category_annotation(class_id, annotation_cache)
            if cached_annotation is None:
                continue
            annotation_data, images_by_filename = cached_annotation
            image_filename = _normalized_filename(original_name)
            normalized_key = image_filename.casefold()
            if normalized_key in saved_names:
                continue
            image_info = images_by_filename.get(normalized_key)
            if image_info is None:
                continue
            if not annotation_data.get("annotations"):
                continue
            if not any(
                annotation.get("image_id") == image_info.get("id")
                for annotation in annotation_data["annotations"]
            ):
                continue

            try:
                _save_pair(record, image_info, annotation_data, image_filename)
            except (OSError, TypeError, ValueError, KeyError) as error:
                LOGGER.warning(
                    "Could not save matched image %s: %s",
                    original_name,
                    error,
                )
                continue

            saved_names.add(normalized_key)
            captions.append(
                {
                    "image_file": image_filename,
                    "caption": f"a photo of a {class_name}",
                }
            )
            if len(captions) % 10 == 0:
                print(f"Found {len(captions)}/{TARGET_PAIRS} matched pairs.")
            if len(captions) == TARGET_PAIRS:
                break

        del shard_stream

    with CAPTIONS_PATH.open("w", newline="", encoding="utf-8") as captions_file:
        writer = csv.DictWriter(captions_file, fieldnames=("image_file", "caption"))
        writer.writeheader()
        writer.writerows(captions)

    if len(captions) != TARGET_PAIRS:
        raise RuntimeError(
            f"Scanned all {SHARD_COUNT} shards but found only "
            f"{len(captions)}/{TARGET_PAIRS} annotated image pairs."
        )

    print(
        f"Saved exactly {TARGET_PAIRS} matched image/mask pairs to {SAMPLE_ROOT} "
        f"after scanning {scanned} images."
    )
    return len(captions)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    build_dataset()


if __name__ == "__main__":
    main()
