<div align="center">

# Directional Importance Matrix in VLMs (Extended FIxLIP)

[![arXiv](http://img.shields.io/badge/Paper-arxiv.2508.05430-FF6B6B.svg)](https://arxiv.org/abs/2508.05430)
[![Conference](http://img.shields.io/badge/NeurIPS-2025-FFD93D.svg)](https://neurips.cc/Conferences/2025)

</div>

This repository contains a research extension of FIxLIP, the NeurIPS 2025
method for explaining image-text similarity in vision-language models. The
original paper is:

> H. Baniecki, M. Muschalik, F. Fumagalli, B. Hammer, E. Hüllermeier, and
> P. Biecek. **Explaining Similarity in Vision-Language Encoders with Weighted
> Banzhaf Interactions**. *Advances in Neural Information Processing Systems*,
> 2025.

**TL;DR:** This project replaces FIxLIP's image-patch masking with semantic
part masks from PartImageNet++. It measures how perturbing one semantic region
changes the attribution of another, representing that dependency with a
directional importance matrix.

## Project Goal

FIxLIP treats image-text similarity as a cooperative game and explains it using
interactions between image patches and text tokens. This extension focuses on
the image side: PartImageNet++ supplies the semantic part masks, the text
remains complete, and no segmentation model is used to generate masks.

For semantic regions \(i\) and \(j\), the directional matrix is

\[
M_{ij} = \phi(i) - \phi(i \mid j\ \mathrm{perturbed}),
\]

where \(\phi(i)\) is the region attribution and region \(j\) is hidden using
the configured perturbation method (Telea inpainting by default). Comparing
\(M_{ij}\) with \(M_{ji}\) tests whether the dependency between two parts is
asymmetric. The calibration workflow compares CLIP's measured mask similarity
\(v(M)\) with a fitted prediction \(v'(M)\), and evaluates interaction orders
1, 2, and 3.

## Course Information

This project was developed for **IN1157 - Sistemas Inteligentes Híbridos
(Sistemas Multimodais)**, taught by **Professor faos@cin** at **UFPE** in
**2026.2**.

## Setup

Create and activate a Python virtual environment:

```bash
python -m venv .venv
```

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS or Linux
source .venv/bin/activate
```

Install dependencies with pip:

```bash
pip install -r requirements.txt
```

**Dependency manifest note:** this repository currently has no
`requirements.txt`. The checked-in environment specifications are `env.yml`
and `env_faster.yml`; for a Conda setup, use one of them:

```bash
conda env create -f env_faster.yml
conda activate fixlip_faster
```

The ImageNet-1K dataset may require Hugging Face access approval and
authentication. The 50-image dataset builder also downloads the matching
PartImageNet++ annotations.

## Getting Started

Open the notebooks under `notebooks/` and run their cells in order:

1. [`Tier1.ipynb`](notebooks/Tier1.ipynb) walks through semantic-region
   alignment, region perturbation, attribution, directional matrix
   calculation, mask similarity, and least-squares calibration.
2. [`Tier2_Analysis.ipynb`](notebooks/Tier2_Analysis.ipynb) runs the
   higher-order, background, timing, robustness, and qualitative analyses.
   The shapiq `RegressionFBII` path is a fallback approximation, not the
   paper's exact ProxySHAP implementation.
3. [`Final_Test_50.ipynb`](notebooks/Final_Test_50.ipynb) runs batch metrics
   and plots for the 50-image sample. Build the matched sample first:

   ```bash
   python src/build_dataset.py
   ```

   The builder scans ImageNet-1K parquet shards in order and writes matched
   images, per-image PartImageNet++ COCO masks, and captions under
   `data/sample_50/`. The notebook reads the captions and writes batch results
   to `results/batch_50_results.csv`.

The core model used in the semantic-region workflow is
`openai/clip-vit-base-patch32`.

## Project Structure

```text
.
├── src/
│   ├── attribution.py          # Region attribution and CLIP loading
│   ├── batch_runner.py         # Per-image metrics and CSV output
│   ├── build_dataset.py        # Build the matched 50-image sample
│   ├── mask_similarity.py      # CLIP mask values and calibration
│   ├── matrix.py               # Directional region matrix
│   ├── perturbation.py         # Region perturbation interface
│   ├── tier2_analysis.py       # Tier 2 analyses and plots
│   └── symmetry/               # Image/mask data utilities
├── notebooks/
│   ├── example.ipynb
│   ├── example_faster.ipynb
│   ├── semantic_fixlip.ipynb
│   ├── Tier1.ipynb
│   ├── Tier2_Analysis.ipynb
│   └── Final_Test_50.ipynb
├── data/                       # Local datasets and generated samples
├── results/                    # Generated CSVs, plots, and experiment outputs
├── tests/                      # Focused tests for region handling
├── analysis/                   # FIxLIP evaluation examples
├── experiments/                # FIxLIP experiment scripts
├── exclip/                     # exCLIP comparison code
├── gradeclip/                  # Grad-ECLIP comparison code
├── assets/                     # Paper and example assets
├── env.yml
└── env_faster.yml
```

## Citation

If you use this project, please cite the original FIxLIP paper:

```bibtex
@inproceedings{baniecki2025explaining,
    title     = {Explaining Similarity in Vision-Language Encoders
                 with Weighted Banzhaf Interactions},
    author    = {Hubert Baniecki and Maximilian Muschalik and Fabian Fumagalli
                 and Barbara Hammer and Eyke H{\"u}llermeier and
                 Przemyslaw Biecek},
    booktitle = {Advances in Neural Information Processing Systems},
    year      = {2025},
    url       = {https://openreview.net/forum?id=on22Rx5A4F}
}
```

## Acknowledgements

This research extension builds on FIxLIP and uses
[`shapiq`](https://github.com/mmschlk/shapiq) for interaction-value
approximation. PartImageNet++ provides the semantic part masks used in the
image-region workflow.
