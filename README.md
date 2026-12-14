# cae3d-moyamoya-cbf-synthesis

Code for **Synthesizing Post-Acetazolamide Cerebral Blood Flow Maps from Baseline MRI in Moyamoya Using 3D
Generative AI**. Julia Huang, Camila Gonzalez, Rydham Goyal, Aja Zou, Sasha Alexander, Michael Moseley, Moss Y.
Zhao\*, Gary K. Steinberg\* (\*shared senior authorship). *Proceedings of the 11th Machine Learning for
Healthcare Conference*, PMLR 340:611–635, 2026.

**Paper:** <https://proceedings.mlr.press/v340/huang26b.html> ·
**PDF:** <https://raw.githubusercontent.com/mlresearch/v340/main/assets/huang26b/huang26b.pdf>

**TL;DR.** In Moyamoya disease, a blood-flow scan taken after an acetazolamide challenge shows how
much reserve the brain's vessels have, but the challenge adds burden for patients. This project
predicts the post-challenge cerebral blood flow map from the baseline scan alone. A 3D conditional
autoencoder (CAE3D) is compared against diffusion, neural-operator, ResNet, 2D and foundation-model
baselines. The paper also looks at regional failures that whole-brain average metrics can hide.

## About

The project predicts a post-acetazolamide (ACZ) cerebral blood flow (CBF) map from a baseline (pre-ACZ) ASL CBF
map in Moyamoya disease.

- **CAE3D (proposed):** a 3D conditional autoencoder (MONAI 3D U-Net, L1 + SSIM loss).
- **Baselines:** 3D diffusion variants, an FNO, a 3D ResNet, a 2D slice model, and frozen-encoder foundation
  adapters.

**Results:** see the paper. This repository is not yet a turnkey reproduction of the paper's tables.

This is research software for retrospective feasibility work. It is **not** a clinical tool.

## Models and scripts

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

`Diffusion_3D_Latent/`, `Diffusion_MAISI/`, `Diffusion_Option1/` and `Diffusion_Option2/` are exploratory and
not part of the paper.

## Usage

```bash
pip install -r requirements.txt

# CAE3D, seed 42
SEED=42 python scripts/week7_train_unet3d.py

# Evaluate an existing checkpoint instead of training
WEEK7_EVAL_ONLY=1 python scripts/week7_train_unet3d.py
```

Scripts are configured through environment variables (see each script's docstring).

**No patient data or trained weights are included.** For data access and the expected file layout, see
[`data/README.md`](data/README.md).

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
