# ASV-UNet-PapSmear

Reproducible PyTorch pipeline for **ASV-UNet**: overlapping cervical cell instance segmentation in Pap smear cytology images using ACIP luminance conditioning, a 3-class Cytology-Guided Attention Module (CGAM), and discrete 8-connected Geodesic Voronoi partitioning (SPI-VG).

> **Note:** This repository provides a segmentation research pipeline on RepoMedUNM. Automated cell counts, N/C ratios, Bethesda grading, and clinical diagnostic utility were not evaluated.

## Key Results (Held-Out Test Set, *N* = 63)

Evaluated with `seed = 42` on a deterministic image-level split of 413 Pap smear images (`289 train / 61 val / 63 test`; synthetic EDT-watershed fallback instance ground truth is explicitly flagged in the pipeline logs and manuscript).

| Method | Dice (macro) | IoU (macro) | AJI (macro ± SD) | Inst-F1 (macro) | BER₂px (macro) | Runtime (ms/img) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| UNet_Raw | 0.9771 | 0.9554 | 0.7748 ± 0.2109 | 0.7574 | 4.37% | 30.67 |
| ResUNet_Raw | 0.9782 | 0.9575 | 0.7806 ± 0.2095 | 0.7757 | 3.95% | 35.62 |
| DDUSeg-Net (Lite) | 0.9606 | 0.9289 | 0.7326 ± 0.2284 | 0.6022 | 9.15% | 6.50 |
| CGAM (Stage 2 Only) | 0.9709 | 0.9438 | 0.8071 ± 0.1836 | 0.8250 | 7.67% | 36.03 |
| A12_CC (Fused Ω, CC) | 0.9777 | 0.9565 | 0.7804 ± 0.2108 | 0.7565 | 3.91% | 103.87 |
| A13_OrdWS (Fused Ω, EDT-WS) | 0.9777 | 0.9565 | 0.8877 ± 0.1525 | 0.8452 | 3.65% | 113.78 |
| **A14_SPI_VG (Proposed)** | **0.9777** | **0.9565** | **0.9076 ± 0.1134** | **0.8621** | **3.74%** | **172.08** |
| Cellpose3 (`denoise_cyto3`, val-tuned) | 0.9291 | 0.8746 | 0.5574 ± 0.2508 | 0.6334 | 17.86% | 178.25 |

- **Trainable parameters (3-branch ASV-UNet):** `23,473,976` (`unet_acip`: 7,702,977; `resunet_acip`: 8,047,233; `cgam`: 7,723,766).
- **Validation-tuned SPI-VG parameters:** `tau_seed = 0.30`, `geodesic_alpha = 2.0`, `min_seed_area = 5`.
- **Peak CUDA VRAM:** `445.38 MB`.

## Repository Contents

- `ASV_UNet_Pipeline_BSPC_v2_1.py` — Complete end-to-end training/evaluation script (`RETRAIN_MODELS = []` by default for evaluation-only reproduction).
- `requirements.txt` — Core Python package dependencies (tested with `cellpose==3.1.1.1`).
- `results/` *(optional upload)* — Exported manifests and CSV metrics (`config.json`, `split_manifest.csv`, `summary_macro_pooled_test.csv`, `per_image_metrics_test.csv`, `statistical_tests_vs_A14.csv`, `val_tuning_results.csv`).

## Dataset Availability & Exclusions

Raw Pap smear images from **RepoMedUNM** are governed by the dataset's original access policies and are **not redistributed** in this repository. After applying quality screening (`423 -> 413` images), 10 severely degraded images were excluded:
- Defocus/blur with heavy inflammatory infiltrate (3): `Picture 2952.jpg`, `Picture 4751.jpg`, `Picture 4842.jpg`
- Extreme full-field confluent cytoplasmic sheets (5): `Picture 4740.jpg`, `Picture 4743.jpg`, `Picture 4745.jpg`, `Picture 4757.jpg`, `Picture 4760.jpg`
- Heavy stain precipitation / debris artifacts (2): `CV 2100189-140004.jpg`, `CV 1904662-140006 (1).jpg`

## Quick Start

```bash
pip install -r requirements.txt
python ASV_UNet_Pipeline_BSPC_v2_1.py
```

Update `IMG_DIR`, `MASK_DIR`, and `OUTPUT_DIR` inside `CONFIG` at the top of `ASV_UNet_Pipeline_BSPC_v2_1.py` to match your local or Google Drive paths. Large `.pth` model checkpoints are hosted separately (exceeding GitHub's 100 MB per-file limit).

## License

Released under the **MIT License**.
