# Synthesizing Post-Acetazolamide Cerebral Blood Flow Maps from Baseline MRI in Moyamoya Using 3D Generative AI

Julia Huang, Camila Gonzalez, Rydham Goyal, Aja Zou, Sasha Alexander, Michael Moseley, Moss Y.
Zhao\*, Gary K. Steinberg\* (\*shared senior authorship). *Proceedings of the 11th Machine Learning for
Healthcare Conference*, PMLR 340:611–635, 2026.

**Paper:** <https://proceedings.mlr.press/v340/huang26b.html> ·
**PDF:** <https://raw.githubusercontent.com/mlresearch/v340/main/assets/huang26b/huang26b.pdf>

Can a baseline MRI predict how cerebral blood flow (CBF) changes after acetazolamide (ACZ)? In this retrospective study, CAE3D had the lowest whole-brain mean absolute error, but underestimated the mean increase across vascular territories.

## Published results

Selected rows from **Table 1** of the [MLHC paper](https://proceedings.mlr.press/v340/huang26b.html). Values are cohort means ± half the bootstrap 95% confidence interval. The full table includes 11 models, with a separate evaluation protocol for the two foundation-model adapters.

| Model | MAE ↓ | SSIM ↑ | PSNR (dB) ↑ |
| --- | ---: | ---: | ---: |
| **CAE3D** | **0.066 ± 0.001** | 0.80 ± 0.01 | 24.0 ± 0.1 |
| FNO 3D | 0.072 ± 0.016 | 0.78 ± 0.06 | 24.0 ± 1.3 |
| ResNet 3D | 0.072 ± 0.008 | 0.80 ± 0.04 | 23.2 ± 0.8 |
| Patch 3D | 0.078 ± 0.016 | 0.71 ± 0.06 | 22.9 ± 1.4 |

**Regional limitation.** The mean territorial increase in CBF was 25.8% in the measurements and 16.6% in CAE3D predictions (Table 4). External and prospective validation is still needed. This software is for research use only.

<img src="figure-6.png" width="620" alt="Baseline, CAE3D prediction, measured post-ACZ scan and error for the best, median and worst held-out cases by PSNR">

*Figure 6 from Huang et al., MLHC 2026. The bottom row shows a large reconstruction error despite the low cohort-average MAE.*

## Architecture

```mermaid
flowchart LR
    A[Baseline ASL CBF] --> B[3D encoder] --> C[Bottleneck] --> D[3D decoder] --> E[Predicted post-ACZ CBF]
    B -->|Skip connections| D
```

The [MONAI 3D U-Net](scripts/week7_train_unet3d.py) uses three downsampling stages and 16, 32, 64 and 128 channels. Training combines L1 and SSIM losses.

## Published models and ablations

| Model | Training script |
|---|---|
| CAE3D (ours) | `scripts/week7_train_unet3d.py` |
| CAE3D-ES (early-stopping ablation) | `UNet_3D/model_3d.py` |
| ResNet 3D (+ Tied-Augment variant) | `scripts/week7_train_resnet3d.py`, `scripts/week9/week9_train_resnet3d_tied.py` |
| CAE 2D | `scripts/week7_train_unet2d.py` |
| FNO 3D | `NeuralOperators/fno_3d_finetune_slice_brain.py` |
| Patch 3D | `Diffusion_3D_PatchVolume/train_patch_diffusion.py` |
| Hybrid 3D | `Hybrid_UNet_Diffusion/unet_diffusion_hybrid.py` |
| Cold 3D | `Diffusion_ColdDiffusion_3D/model_3d.py` |
| Residual 3D / Residual 3D tips | `Diffusion_ResidualDiffusion_3D/model_3d.py`, `Diffusion_ResidualDiffusion_3D/model_3d_with_tips.py` |
| DDPM 3D | `Diffusion_baseline_3D/diffusion_model_3d.py` |
| Med3DVLM, SAM-Med3D adapters | `third_party_foundation_3d/` |

**Residual 3D tips collapses, as reported in the paper (Appendix C).** A NaN in its cosine noise schedule is set
to zero at every sampling step, so the model returns its input. Its scores therefore do not reflect a learned
mapping.

## Exploratory experiments

`Diffusion_3D_Latent/`, `Diffusion_MAISI/`, `Diffusion_Option1/` and `Diffusion_Option2/` are exploratory and
not part of the paper.

## Quickstart with synthetic data

Run these commands from the repository root in a fresh Python environment. The [metric tests](tests/test_metrics.py) use seeded synthetic 3D volumes and check SSIM, PSNR and empty-mask handling without a GPU or patient data.

```bash
python -m pip install numpy nibabel scipy scikit-image pytest
python -m pytest -q tests/test_metrics.py
```

## Training with authorized data

The Stanford cohort cannot be redistributed publicly. See [data access and layout](data/README.md) for institutional and ethics requirements. No patient volumes or trained weights are included.

The commands below exercise the Week 7 pipeline. Its default cohort differs from the paper’s combined cohort, so these commands alone do not reproduce the tables.

```bash
pip install -r requirements.txt

# CAE3D, seed 42
SEED=42 python scripts/week7_train_unet3d.py

# Evaluate an existing checkpoint instead of training
WEEK7_EVAL_ONLY=1 python scripts/week7_train_unet3d.py
```

Scripts are configured through environment variables (see each script's docstring).

## Citation

```bibtex
@InProceedings{pmlr-v340-huang26b,
  title     = {Synthesizing Post-Acetazolamide Cerebral Blood Flow Maps from Baseline MRI in Moyamoya Using 3D Generative AI},
  author    = {Huang, Julia and Gonzalez, Camila and Goyal, Rydham and Zou, Aja and Alexander, Sasha and Moseley, Michael and Zhao, Moss Y. and Steinberg, Gary K.},
  booktitle = {Proceedings of the 11th Machine Learning for Healthcare Conference},
  pages     = {611--635},
  year      = {2026},
  volume    = {340},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v340/huang26b.html}
}
```

## License

BSD 3-Clause — see [`LICENSE`](LICENSE).
