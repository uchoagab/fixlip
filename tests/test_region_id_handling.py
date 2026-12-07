import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

from src import attribution, mask_similarity, matrix, tier2_analysis
from src.perturbation import perturbar_regiao
from src.tier2_analysis import _run_fbii_fallback


class RegionIdHandlingTests(unittest.TestCase):
    def test_calcular_phi_base_uses_explicit_sparse_region_ids(self):
        mask = np.zeros((224, 224), dtype=np.int32)
        mask[:, :75] = 1
        mask[:, 150:] = 6
        saliency = np.zeros((224, 224), dtype=np.float32)
        saliency[mask == 1] = 0.25
        saliency[mask == 6] = 0.75
        with patch.object(
            attribution,
            "get_attribution_map",
            return_value=saliency,
        ):
            values = attribution.calcular_phi_base(
                Image.new("RGB", (224, 224)),
                "caption",
                mask,
                region_ids=[1, 6],
            )

        np.testing.assert_allclose(values, [0.25, 0.75])

    def test_directional_matrix_perturbs_only_explicit_present_regions(self):
        mask = np.zeros((224, 224), dtype=np.int32)
        mask[:, :112] = 1
        mask[:, 112:] = 6
        image = Image.new("RGB", (224, 224))
        attribution_values = iter(
            (
                np.asarray([0.8, 0.4]),
                np.asarray([0.5, 0.4]),
                np.asarray([0.8, 0.1]),
            )
        )
        perturbed_ids = []
        perturbation_methods = []
        with (
            patch.object(
                matrix,
                "calcular_phi_base",
                side_effect=lambda *args, **kwargs: next(attribution_values),
            ),
            patch.object(
                matrix,
                "perturbar_regiao",
                side_effect=lambda image, mask, region_id, method: (
                    perturbed_ids.append(region_id)
                    or perturbation_methods.append(method)
                    or image
                ),
            ),
        ):
            result = matrix.compute_directional_matrix(
                image,
                "caption",
                mask,
                region_ids=[1, 6],
            )

        self.assertEqual(perturbed_ids, [1, 6])
        self.assertEqual(perturbation_methods, ["inpaint", "inpaint"])
        np.testing.assert_allclose(result, [[0.3, 0.0], [0.0, 0.3]])

    def test_mask_similarity_always_preserves_background_pixels(self):
        class FakeProcessor:
            def __call__(self, images, text, return_tensors):
                self.pixels = np.asarray(images).copy()
                return {}

        class FakeModel:
            logit_scale = torch.tensor(0.0)

            def __call__(self, **kwargs):
                return type(
                    "Output",
                    (),
                    {"logits_per_image": torch.tensor([[0.5]])},
                )()

        processor = FakeProcessor()
        pixels = np.full((2, 2, 3), 100, dtype=np.uint8)
        mask = np.asarray([[0, 1], [6, 6]], dtype=np.int32)
        with patch.object(
            mask_similarity,
            "_load_clip",
            return_value=(FakeModel(), processor),
        ):
            mask_similarity.compute_mask_similarity(
                Image.fromarray(pixels),
                "caption",
                mask,
                visible_regions=[1],
                method="zero",
            )

        np.testing.assert_array_equal(processor.pixels[0, 0], pixels[0, 0])
        np.testing.assert_array_equal(processor.pixels[0, 1], pixels[0, 1])
        np.testing.assert_array_equal(processor.pixels[1, 0], [0, 0, 0])
        np.testing.assert_array_equal(processor.pixels[1, 1], [0, 0, 0])

    def test_calibration_fits_background_and_sparse_ids(self):
        mask = np.asarray([[0, 1], [6, 6]], dtype=np.int32)

        def fake_similarity(
            image,
            text,
            mask_array,
            visible_regions,
            device,
            method,
        ):
            return 0.1 + sum(
                {1: 0.2, 6: 0.4}.get(region_id, 0.0)
                for region_id in visible_regions
            )

        with patch.object(
            mask_similarity,
            "compute_mask_similarity",
            side_effect=fake_similarity,
        ):
            intercept, phi, pair_matrix = mask_similarity.calibrate_coefficients(
                Image.new("RGB", (2, 2)),
                "caption",
                mask,
                region_ids=[1, 6],
            )

        self.assertEqual(phi.shape, (3,))
        self.assertEqual(pair_matrix.shape, (3, 3))
        self.assertTrue(np.isfinite(intercept))
        self.assertTrue(np.isfinite(phi).all())
        self.assertTrue(np.isfinite(pair_matrix).all())
        np.testing.assert_allclose(phi, [0.0, 0.2, 0.4], atol=1e-10)
        np.testing.assert_allclose(pair_matrix[0], 0.0, atol=1e-10)

    def test_region_perturbation_defaults_to_inpainting(self):
        pixels = np.zeros((40, 40, 3), dtype=np.uint8)
        pixels[:, :, 0] = np.arange(40, dtype=np.uint8)[None, :] * 5
        pixels[:, :, 1] = np.arange(40, dtype=np.uint8)[:, None] * 5
        mask = np.zeros((40, 40), dtype=np.int32)
        mask[14:26, 14:26] = 1

        result = np.asarray(
            perturbar_regiao(Image.fromarray(pixels), mask, region_id=1)
        )

        self.assertEqual(result.shape, pixels.shape)
        self.assertTrue(np.all(result[14:26, 14:26, :2] != 0))

    def test_mask_similarity_defaults_to_inpainting_hidden_regions(self):
        class FakeProcessor:
            def __call__(self, images, text, return_tensors):
                self.pixels = np.asarray(images).copy()
                return {}

        class FakeModel:
            logit_scale = torch.tensor(0.0)

            def __call__(self, **kwargs):
                return type(
                    "Output",
                    (),
                    {"logits_per_image": torch.tensor([[0.5]])},
                )()

        processor = FakeProcessor()
        pixels = np.zeros((20, 20, 3), dtype=np.uint8)
        pixels[:, :, 0] = np.arange(20, dtype=np.uint8)[None, :] * 10
        pixels[:, :, 1] = np.arange(20, dtype=np.uint8)[:, None] * 10
        mask = np.zeros((20, 20), dtype=np.int32)
        mask[6:14, 6:14] = 1
        with patch.object(
            mask_similarity,
            "_load_clip",
            return_value=(FakeModel(), processor),
        ):
            mask_similarity.compute_mask_similarity(
                Image.fromarray(pixels),
                "caption",
                mask,
                visible_regions=[],
            )

        self.assertTrue(np.all(processor.pixels[6:14, 6:14, :2] != 0))

    def test_explicit_region_ids_reject_ids_missing_from_mask(self):
        mask = np.zeros((224, 224), dtype=np.int32)
        mask[:, :112] = 1
        mask[:, 112:] = 6

        with self.assertRaisesRegex(ValueError, "absent from mask_array"):
            matrix.compute_directional_matrix(
                Image.new("RGB", (224, 224)),
                "caption",
                mask,
                region_ids=[1, 5],
            )

    def test_fbii_fallback_reports_actual_coalition_evaluations(self):
        class FakeGame:
            n_players = 5

            def __call__(self, coalitions):
                return np.sum(coalitions, axis=1).astype(float)

        interaction_values, evaluation_count = _run_fbii_fallback(
            FakeGame(),
            budget=8,
        )

        self.assertEqual(evaluation_count, 8)
        self.assertIsNotNone(interaction_values)

    def test_fixlip_robustness_returns_cosine_and_total_evaluations(self):
        model = Mock()
        model.to.return_value = model
        model.eval.return_value = model
        interaction_values = [
            SimpleNamespace(values=np.asarray([1.0, 2.0])),
            SimpleNamespace(values=np.asarray([2.0, 4.0])),
        ]
        game = SimpleNamespace(n_players=2)

        with (
            patch(
                "transformers.CLIPModel.from_pretrained",
                return_value=model,
            ),
            patch("transformers.CLIPProcessor.from_pretrained"),
            patch(
                "src.game_huggingface.VisionLanguageGame",
                return_value=game,
            ),
            patch.object(
                tier2_analysis,
                "add_gaussian_noise",
                side_effect=lambda image, sigma: image,
            ),
            patch.object(
                tier2_analysis,
                "_run_fbii_fallback",
                side_effect=[
                    (interaction_values[0], 8),
                    (interaction_values[1], 8),
                ],
            ),
        ):
            similarity, evaluation_count = tier2_analysis.compute_fixlip_robustness(
                Image.new("RGB", (4, 4)),
                "caption",
            )

        self.assertAlmostEqual(similarity, 1.0)
        self.assertEqual(evaluation_count, 16)


if __name__ == "__main__":
    unittest.main()
