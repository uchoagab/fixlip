import csv
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import random
import time
from typing import Any, cast

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import seaborn as sns
import torch
from PIL import Image

from .attribution import get_attribution_map
from .data_utils import (
    add_gaussian_noise,
    load_image_and_mask,
    load_mask_from_coco,
)
from .mask_similarity import (
    calibrate_coefficients,
    compute_mask_similarity,
    predict_mask_similarity,
    quadratic_difference,
)
from .matrix import compute_directional_matrix


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "openai/clip-vit-base-patch32"


@dataclass
class Tier2Analysis:
    image_pil: Image.Image
    mask_array: np.ndarray
    caption: str
    region_ids: tuple[int, ...]
    device: str
    intercept_calibrated: float
    phi_calibrated: np.ndarray
    M_calibrated: np.ndarray

    @property
    def calibration_region_ids(self) -> tuple[int, ...]:
        if np.any(self.mask_array == 0) and 0 not in self.region_ids:
            return (0, *self.region_ids)
        return self.region_ids


def prepare_tier2_analysis(
    test_dir: str | Path | None = None,
    device: str | None = None,
) -> Tier2Analysis:
    """Load Tier 2 inputs and cache their order-2 calibration."""
    data_dir = Path(test_dir) if test_dir is not None else PROJECT_ROOT / "tests"
    if not data_dir.is_absolute():
        data_dir = (Path.cwd() / data_dir).resolve()
        if not data_dir.exists():
            data_dir = (PROJECT_ROOT / test_dir).resolve()

    image_path = data_dir / "test_img.JPEG"
    mask_path = data_dir / "test_mask.json"
    with Image.open(image_path) as source_image:
        source_image_size = source_image.size

    image_pil, _ = load_image_and_mask(
        image_path,
        mask_path=None,
        target_size=224,
    )
    mask_array, _ = load_mask_from_coco(
        mask_path,
        image_size=(224, 224),
        source_image_size=source_image_size,
    )

    caption = None
    with (data_dir / "captions.csv").open(
        "r",
        newline="",
        encoding="utf-8",
    ) as captions_file:
        for row in csv.DictReader(captions_file):
            if Path(row["image_file"]).stem.lower() == image_path.stem.lower():
                caption = row["caption"]
                break
    if caption is None:
        raise ValueError(f"No caption found for {image_path.name}")

    region_ids = tuple(
        sorted(
            int(region_id)
            for region_id in np.unique(mask_array)
            if int(region_id) != 0
        )
    )
    if not region_ids:
        raise ValueError("The loaded mask contains no non-background regions")

    device_name = device or ("cuda" if torch.cuda.is_available() else "cpu")
    intercept, phi, matrix = calibrate_coefficients(
        image_pil,
        caption,
        mask_array,
        device=device_name,
        max_order=2,
        region_ids=region_ids,
        method="inpaint",
    )
    print(f"Caption: {caption}")
    print(f"Region IDs: {list(region_ids)}")
    print("Order-2 calibrated matrix stored in M_calibrated.")

    return Tier2Analysis(
        image_pil=image_pil,
        mask_array=mask_array,
        caption=caption,
        region_ids=region_ids,
        device=device_name,
        intercept_calibrated=intercept,
        phi_calibrated=phi,
        M_calibrated=matrix,
    )


def _evaluation_subsets(region_ids: tuple[int, ...]) -> list[tuple[int, ...]]:
    if len(region_ids) <= 6:
        subsets = [
            subset
            for subset_size in range(1, len(region_ids) + 1)
            for subset in combinations(region_ids, subset_size)
        ]
    else:
        sample_size = min(30, (1 << len(region_ids)) - 1)
        rng = random.Random(0)
        subsets = []
        seen: set[tuple[int, ...]] = set()
        while len(subsets) < sample_size:
            subset = tuple(
                region_id
                for region_id in region_ids
                if rng.getrandbits(1)
            )
            if subset and subset not in seen:
                subsets.append(subset)
                seen.add(subset)
    return [()] + subsets


def compare_higher_orders(analysis: Tier2Analysis) -> dict[int, float]:
    """Compute and plot coalition MSE for interaction orders one through three."""
    visible_subsets = _evaluation_subsets(analysis.calibration_region_ids)
    real_values = {
        subset: compute_mask_similarity(
            analysis.image_pil,
            analysis.caption,
            analysis.mask_array,
            subset,
            device=analysis.device,
            method="inpaint",
        )
        for subset in visible_subsets
    }

    errors: dict[int, float] = {}
    for max_order in (1, 2, 3):
        if max_order == 2:
            intercept = analysis.intercept_calibrated
            phi = analysis.phi_calibrated
            pair_matrix = analysis.M_calibrated
            triple_coefficients = None
        else:
            fit = calibrate_coefficients(
                analysis.image_pil,
                analysis.caption,
                analysis.mask_array,
                device=analysis.device,
                max_order=max_order,
                region_ids=analysis.region_ids,
                method="inpaint",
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

        squared_errors = [
            quadratic_difference(
                real_values[subset],
                predict_mask_similarity(
                    phi,
                    pair_matrix,
                    subset,
                    phi_0=intercept,
                    max_order=max_order,
                    triple_coefficients=triple_coefficients,
                    coefficient_region_ids=analysis.calibration_region_ids,
                ),
            )
            for subset in visible_subsets
        ]
        errors[max_order] = float(np.mean(squared_errors))
        print(f"max_order={max_order}: MSE={errors[max_order]:.8f}")

    fig, ax = plt.subplots(figsize=(7, 4))
    orders = list(errors)
    ax.bar(orders, [errors[order] for order in orders], color="steelblue")
    ax.set(
        xticks=orders,
        xlabel="Interaction order",
        ylabel="Mean squared error",
        title="Calibration error by max_order",
    )
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    plt.show()
    return errors


def analyze_background(analysis: Tier2Analysis) -> dict[str, Any]:
    """Measure background attribution and plot it beside calibrated part terms."""
    attribution_map = get_attribution_map(
        analysis.image_pil,
        analysis.caption,
        device=analysis.device,
    )
    background_pixels = analysis.mask_array == 0
    if not np.any(background_pixels):
        raise ValueError("The mask has no background pixels")
    total_attribution = float(attribution_map.sum())
    if total_attribution <= 0:
        raise ValueError("The attribution map has no positive total attribution")

    phi_background = float(attribution_map[background_pixels].mean())
    background_percentage = (
        100.0 * float(attribution_map[background_pixels].sum()) / total_attribution
    )

    labels = list(analysis.calibration_region_ids)
    matrix = analysis.M_calibrated.copy()

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        matrix,
        xticklabels=labels,
        yticklabels=labels,
        cmap="vlag",
        center=0,
        ax=ax,
    )
    ax.add_patch(
        plt.Rectangle(
            (0, 0),
            1,
            len(labels),
            fill=False,
            edgecolor="gold",
            linewidth=2.5,
        )
    )
    ax.add_patch(
        plt.Rectangle(
            (0, 0),
            len(labels),
            1,
            fill=False,
            edgecolor="gold",
            linewidth=2.5,
        )
    )
    ax.set(
        title="Calibrated pair terms including background",
        xlabel="Region ID",
        ylabel="Region ID",
    )
    fig.tight_layout()
    plt.show()

    print(f"Background base attribution phi(0): {phi_background:.6f}")
    print(f"Percentage of total attribution from background: {background_percentage:.2f}%")
    return {
        "phi_background": phi_background,
        "background_percentage": background_percentage,
        "matrix": matrix,
        "labels": labels,
    }


def _run_fbii_fallback(
    game: Any,
    budget: int,
    random_state: int = 0,
) -> tuple[Any, int]:
    from shapiq.approximator import RegressionFBII

    if budget < 2:
        raise ValueError("The fallback evaluation budget must be at least 2")

    approximator = RegressionFBII(
        n=game.n_players,
        max_order=2,
        random_state=random_state,
    )
    evaluation_count = 0

    def counted_game(coalitions: np.ndarray) -> np.ndarray:
        nonlocal evaluation_count
        evaluation_count += 1 if coalitions.ndim == 1 else coalitions.shape[0]
        return game(coalitions)

    interaction_values = approximator.approximate(
        budget=budget,
        game=counted_game,
    )
    return interaction_values, evaluation_count


def _fbii_fallback_budget(
    budget_text: int = 2**6,
    budget_image: int = 2**13,
    max_evaluations: int = 2**13,
) -> int:
    if max_evaluations < 2:
        raise ValueError("max_evaluations must be at least 2")
    budget = min(budget_image * budget_text, max_evaluations)
    if budget < 2:
        raise ValueError("The combined fallback budget must be at least 2")
    return budget


def time_fixlip(
    image_pil: Image.Image,
    text: str,
    budget_text: int = 2**6,
    budget_image: int = 2**13,
    max_evaluations: int = 2**13,
) -> tuple[float, int]:
    """Time shapiq's FBII regression fallback and return seconds and evaluations.

    The joint-game budget is capped because this fallback cannot factor image and text players.
    This shapiq 1.4.1 fallback is not the paper's ProxySHAP.
    """
    from transformers import CLIPModel, CLIPProcessor

    from .game_huggingface import VisionLanguageGame

    budget = _fbii_fallback_budget(
        budget_text=budget_text,
        budget_image=budget_image,
        max_evaluations=max_evaluations,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    game = VisionLanguageGame(
        model=model,
        processor=processor,
        input_image=image_pil,
        input_text=text,
        batch_size=32,
    )

    if device == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()
    _, evaluation_count = _run_fbii_fallback(game, budget, random_state=0)
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - start_time, evaluation_count


def compute_fixlip_robustness(
    image_pil: Image.Image,
    text: str,
    sigma: float = 0.05,
) -> tuple[float, int]:
    """Compare original and noisy FIxLIP FBII interactions by cosine similarity."""
    from transformers import CLIPModel, CLIPProcessor

    from .game_huggingface import VisionLanguageGame

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    noisy_image = add_gaussian_noise(image_pil, sigma=sigma)
    games = (
        VisionLanguageGame(
            model=model,
            processor=processor,
            input_image=image,
            input_text=text,
            batch_size=32,
        )
        for image in (image_pil, noisy_image)
    )
    budget = _fbii_fallback_budget()
    interaction_values = []
    evaluation_count = 0
    for game in games:
        values, count = _run_fbii_fallback(game, budget, random_state=0)
        interaction_values.append(np.asarray(values.values, dtype=np.float64))
        evaluation_count += count

    original_values, noisy_values = interaction_values
    if original_values.shape != noisy_values.shape:
        raise ValueError("Original and noisy FIxLIP interactions must have matching shapes")
    denominator = float(
        np.linalg.norm(original_values) * np.linalg.norm(noisy_values)
    )
    if denominator == 0:
        raise ValueError("Cosine similarity is undefined for zero-norm FIxLIP interactions")
    similarity = float(np.dot(original_values, noisy_values) / denominator)
    return similarity, evaluation_count


def time_proposal(
    image_pil: Image.Image,
    text: str,
    mask_array: np.ndarray,
    n_regioes: int | None = None,
    *,
    region_ids: tuple[int, ...] | list[int] | None = None,
) -> float:
    """Time the directional matrix and order-2 coefficient calibration."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    compute_directional_matrix(
        image_pil,
        text,
        mask_array,
        n_regioes,
        device=device,
        region_ids=region_ids,
        method="inpaint",
    )
    calibrate_coefficients(
        image_pil,
        text,
        mask_array,
        n_regioes,
        device=device,
        max_order=2,
        region_ids=region_ids,
    )

    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - start_time


def compare_timing_methods(analysis: Tier2Analysis) -> dict[str, float | int]:
    """Run, report, and plot the FIxLIP and proposal timing comparison."""
    fixlip_seconds, fixlip_evaluations = time_fixlip(
        analysis.image_pil,
        analysis.caption,
    )
    proposal_seconds = time_proposal(
        analysis.image_pil,
        analysis.caption,
        analysis.mask_array,
        region_ids=analysis.region_ids,
    )

    print(
        "FIxLIP fallback (shapiq RegressionFBII): "
        f"{fixlip_seconds:.2f} seconds, {fixlip_evaluations:,} evaluations"
    )
    print(f"Proposal (directional matrix + calibration): {proposal_seconds:.2f} seconds")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(
        ["FIxLIP fallback (FBII)", "Proposal"],
        [fixlip_seconds, proposal_seconds],
        color=["darkorange", "steelblue"],
    )
    ax.set(ylabel="Seconds", title="Fallback explanation time comparison")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    plt.show()
    return {
        "fixlip_seconds": fixlip_seconds,
        "fixlip_evaluations": fixlip_evaluations,
        "proposal_seconds": proposal_seconds,
    }


def compute_robustness(
    image_pil: Image.Image,
    text: str,
    mask_array: np.ndarray,
    n_regioes: int | None = None,
    sigma: float = 0.05,
    *,
    region_ids: tuple[int, ...] | list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compare original and Gaussian-noised order-2 calibrated matrices."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, original_matrix = calibrate_coefficients(
        image_pil,
        text,
        mask_array,
        n_regioes,
        device=device,
        max_order=2,
        region_ids=region_ids,
    )
    noisy_image = add_gaussian_noise(image_pil, sigma=sigma)
    _, _, noisy_matrix = calibrate_coefficients(
        noisy_image,
        text,
        mask_array,
        n_regioes,
        device=device,
        max_order=2,
        region_ids=region_ids,
    )
    if original_matrix.shape != noisy_matrix.shape:
        raise ValueError("Original and noisy calibrated matrices must have the same shape")

    original_flat = original_matrix.ravel()
    noisy_flat = noisy_matrix.ravel()
    denominator = float(
        np.linalg.norm(original_flat) * np.linalg.norm(noisy_flat)
    )
    if denominator == 0:
        raise ValueError(
            "Cosine similarity is undefined for a zero-norm calibrated matrix"
        )
    similarity = float(np.dot(original_flat, noisy_flat) / denominator)
    return original_matrix, noisy_matrix, similarity


def plot_robustness_matrices(
    original_matrix: np.ndarray,
    noisy_matrix: np.ndarray,
    mask_array: np.ndarray,
    region_ids: tuple[int, ...] | list[int] | None = None,
) -> None:
    """Plot original and noisy calibrated pair matrices using present region IDs."""
    if original_matrix.shape != noisy_matrix.shape:
        raise ValueError("Original and noisy calibrated matrices must have the same shape")
    available_region_ids = tuple(
        sorted(int(region_id) for region_id in np.unique(mask_array))
    )
    object_region_ids = (
        tuple(sorted(int(region_id) for region_id in region_ids))
        if region_ids is not None
        else tuple(region_id for region_id in available_region_ids if region_id != 0)
    )
    if 0 in object_region_ids or set(object_region_ids).difference(available_region_ids):
        raise ValueError("region_ids must contain present non-background IDs")
    region_ids = ((0,) if np.any(mask_array == 0) else ()) + object_region_ids
    if not object_region_ids or len(region_ids) != original_matrix.shape[0]:
        raise ValueError("mask_array region IDs do not fit the calibrated matrix")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(
        original_matrix,
        xticklabels=region_ids,
        yticklabels=region_ids,
        cmap="vlag",
        center=0,
        ax=axes[0],
    )
    axes[0].set_title("Original calibrated matrix")
    sns.heatmap(
        noisy_matrix,
        xticklabels=region_ids,
        yticklabels=region_ids,
        cmap="vlag",
        center=0,
        ax=axes[1],
    )
    axes[1].set_title("Gaussian-noised calibrated matrix")
    fig.tight_layout()
    plt.show()


def plot_fixlip_vs_proposal(
    image_pil: Image.Image,
    text: str,
    mask_array: np.ndarray,
    n_regioes: int | None = None,
    *,
    region_ids: tuple[int, ...] | list[int] | None = None,
) -> Path:
    """Plot FIxLIP, calibrated semantic effects, and directional part effects."""
    from transformers import CLIPModel, CLIPProcessor

    from .fixlip import FIxLIP
    from .game_huggingface import VisionLanguageGame

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    game = VisionLanguageGame(
        model=model,
        processor=processor,
        input_image=image_pil,
        input_text=text,
        batch_size=32,
    )
    approximator = FIxLIP(
        n_players_image=game.n_players_image,
        n_players_text=game.n_players_text,
        mode="banzhaf",
        p=0.5,
        max_order=2,
        random_state=0,
    )
    interaction_values = approximator.approximate_crossmodal(
        game,
        budget=4096,
    )

    _, _, calibrated_matrix = calibrate_coefficients(
        image_pil,
        text,
        mask_array,
        n_regioes,
        device=device,
        max_order=2,
        region_ids=region_ids,
    )
    available_region_ids = tuple(
        sorted(int(region_id) for region_id in np.unique(mask_array))
    )
    object_region_ids = (
        tuple(sorted(int(region_id) for region_id in region_ids))
        if region_ids is not None
        else tuple(region_id for region_id in available_region_ids if region_id != 0)
    )
    if 0 in object_region_ids or set(object_region_ids).difference(available_region_ids):
        raise ValueError("region_ids must contain present non-background IDs")
    if n_regioes is not None and len(object_region_ids) != n_regioes:
        raise ValueError(
            f"n_regioes ({n_regioes}) must match the {len(object_region_ids)} "
            "non-background region IDs in mask_array"
        )
    calibration_region_ids = (
        ((0,) if np.any(mask_array == 0) else ()) + object_region_ids
    )
    proposal_matrix = calibrated_matrix
    directional_matrix = compute_directional_matrix(
        image_pil,
        text,
        mask_array,
        device=device,
        region_ids=object_region_ids,
        method="inpaint",
    )

    n_image_players = game.n_players_image
    player_effects = np.asarray(
        [
            float(interaction_values[(player,)])
            for player in range(game.n_players)
        ],
        dtype=float,
    )
    n_top_players = min(10, game.n_players)
    top_players = (
        np.argsort(np.abs(player_effects))[-n_top_players:][::-1].tolist()
    )
    token_ids = game.inputs["input_ids"][0].tolist()
    text_tokens = game.processor.tokenizer.convert_ids_to_tokens(token_ids)[1:-1]

    interaction_graph = nx.Graph()
    for player in top_players:
        if player < n_image_players:
            label = f"Patch {player + 1}"
        else:
            token_index = player - n_image_players
            label = f"Token: {text_tokens[token_index].replace('</w>', '')}"
        interaction_graph.add_node(
            player,
            label=label,
            effect=player_effects[player],
        )

    for player_a, player_b in combinations(sorted(top_players), 2):
        pair_effect = float(interaction_values[(player_a, player_b)])
        if pair_effect != 0.0:
            interaction_graph.add_edge(player_a, player_b, weight=pair_effect)

    positions = nx.spring_layout(interaction_graph, seed=0)
    node_colors = [
        "tomato" if interaction_graph.nodes[player]["effect"] < 0 else "cornflowerblue"
        for player in interaction_graph.nodes
    ]
    edge_weights = [
        interaction_graph.edges[edge]["weight"]
        for edge in interaction_graph.edges
    ]
    max_edge_weight = max((abs(weight) for weight in edge_weights), default=1.0)
    edge_widths = [
        1.0 + 3.0 * abs(weight) / max_edge_weight
        for weight in edge_weights
    ]
    edge_colors = [
        "crimson" if weight < 0 else "seagreen"
        for weight in edge_weights
    ]
    node_labels = {
        player: interaction_graph.nodes[player]["label"]
        for player in interaction_graph.nodes
    }

    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    nx.draw_networkx(
        interaction_graph,
        pos=positions,
        ax=axes[0],
        labels=node_labels,
        node_color=node_colors,
        edge_color=edge_colors,
        width=edge_widths,
        node_size=1400,
        font_size=8,
        with_labels=True,
    )
    axes[0].set_title("FIxLIP / shapiq: strongest players and pair interactions")
    axes[0].axis("off")
    sns.heatmap(
        proposal_matrix,
        xticklabels=calibration_region_ids,
        yticklabels=calibration_region_ids,
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".3f",
        ax=axes[1],
    )
    axes[1].set_title("Proposal: calibrated semantic-region matrix")
    axes[1].set_xlabel("Region ID")
    axes[1].set_ylabel("Region ID")
    sns.heatmap(
        directional_matrix,
        xticklabels=object_region_ids,
        yticklabels=object_region_ids,
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".3f",
        ax=axes[2],
    )
    axes[2].set_title("Proposal: directional importance matrix")
    axes[2].set_xlabel("Perturbed region j")
    axes[2].set_ylabel("Evaluated region i")
    fig.tight_layout()

    output_path = PROJECT_ROOT / "results" / "fixlip_vs_proposal.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.show()
    print(f"Saved comparison figure to {output_path}")
    return output_path
