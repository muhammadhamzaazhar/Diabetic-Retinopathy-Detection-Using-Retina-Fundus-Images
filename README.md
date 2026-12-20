# Diabetic Retinopathy Detection Using Retina Fundus Images

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
[![Run on Kaggle](https://img.shields.io/badge/Run%20on-Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/work/collections/19336612)
![License](https://img.shields.io/badge/license-MIT-green)

Deep learning models that grade diabetic retinopathy (DR) from a single retinal fundus photograph into five severity levels:

| Grade | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| **Severity** | No DR | Mild | Moderate | Severe | Proliferative DR |

From grade 2 (Moderate) upwards, the patient should be referred to an eye specialist.

<img width="1337" height="679" alt="image" src="https://github.com/user-attachments/assets/dec56be1-f6d9-4e8f-a0e9-ec1c20643dd3" />


**All notebooks (with outputs) are on Kaggle:** [Kaggle Notebook Collection](https://www.kaggle.com/work/collections/19336612)

---

## Research Questions

1. **Does retina-specific pretraining help?** Does RETFound (pretrained on retinal images) beat models pretrained on everyday natural images?
2. **Which model grades best on a fair test, and does combining models help?** Evaluated on a large multi-source dataset after removing data leakage.

## Datasets

| Dataset | Images | Description |
|---|---|---|
| [APTOS 2019](https://www.kaggle.com/datasets/mariaherrerot/aptos2019) | 3,662 | Single source (Aravind Eye Hospital, India), train / val / test = 2,930 / 366 / 366 |
| [Multi-Source Fundus](https://www.kaggle.com/datasets/sehastrajits/fundus-aptosddridirdeyepacsmessidor) | 45,327 files → **24,740 unique** | APTOS, DDR, EyePACS, IDRiD and Messidor combined |

**Leakage fix (multi-source dataset):** the published split contained augmented copies of the same retina across train, validation and test (≈19% of base images shared between splits). We removed duplicates (one image per eye), dropped 28 images with conflicting labels, and rebuilt the split so that each eye and each EyePACS patient appears in only one place:
- **Cross-validation:** 21,216 images, 5-fold `StratifiedGroupKFold`
- **Test:** 3,524 images, held out and used only once at the end

## Notebooks

| # | Notebook | What it does |
|---|---|---|
| 1 | APTOS 2019 - EDA | Class balance, image resolution, quality and pixel statistics |
| 2 | APTOS 2019 - Training | Compares EfficientNet-B3, ConvNeXt-Small, DINOv2, DINOv3 and RETFound; fine-tuning ablation; matched RETFound vs DINOv2 comparison |
| 3 | Multi-Source - EDA | Source composition, augmented copies, data-leakage checks, preprocessing |
| 4 | Multi-Source - Training (CNNs) | EfficientNet-B3 and ConvNeXt-Small, leak-free split, 5-fold CV |
| 5 | Multi-Source - RETFound | RETFound (DINOv2, ViT-L/14) at 336 px, 5-fold CV |
| 6 | Multi-Source - Ensemble | Combines saved predictions of notebooks 4 and 5 (CPU only) |

## Method

- **Preprocessing:** crop to the retina (remove black borders), pad to square, resize and cache
- **Augmentation:** flips, 360° rotation, slight zoom/shift, mild colour jitter, blur and noise
- **Class imbalance:** class-balancing weighted sampler; ordinal-aware SORD loss (multi-source)
- **Fine-tuning:** gradual unfreezing with lower learning rates for earlier layers (CNNs); layer-wise learning-rate decay (ViTs)
- **Extras:** EMA weights, test-time augmentation, decision thresholds tuned only on validation / out-of-fold data
- **Evaluation:** Quadratic Weighted Kappa (QWK), macro-F1, referable-DR ROC-AUC, paired bootstrap 95% CIs, McNemar's test, Grad-CAM

## Results

### APTOS 2019 (test set, 366 images)

| Model | Pretraining | QWK | Macro-F1 | Referable AUC |
|---|---|---|---|---|
| EfficientNet-B3 | ImageNet | 0.919 | 0.647 | 0.986 |
| ConvNeXt-Small | ImageNet | 0.923 | 0.664 | 0.979 |
| DINOv2 ViT-B/14 | Natural images | 0.929 | 0.682 | 0.980 |
| DINOv2 ViT-L/14 | Natural images | 0.921 | 0.684 | 0.984 |
| **RETFound ViT-L/14** | **Retinal images** | **0.934** | **0.694** | 0.978 |

- All fully fine-tuned models scored similarly (QWK ≈ 0.92–0.93). Differences were not statistically significant on 366 test images.
- RETFound's features are much better *before* fine-tuning (linear probe val QWK 0.845 vs 0.748 for DINOv2 ViT-L), but the advantage disappears after full fine-tuning.
- Training only the classifier head is clearly worse (QWK 0.853).

### Multi-Source (leak-free test set, 3,524 images)

| Model | CV Macro-F1 (5 folds) | Test Macro-F1 | Test QWK | Referable AUC |
|---|---|---|---|---|
| EfficientNet-B3 | 0.690 ± 0.011 | 0.710 | 0.846 | 0.948 |
| ConvNeXt-Small | 0.697 ± 0.016 | 0.695 | 0.844 | 0.950 |
| RETFound (336 px) | 0.732 ± 0.010 | 0.742 | 0.880 | 0.964 |
| **Ensemble (weighted mean)** | – | **0.752** | **0.879** | **0.965** |

The final ensemble averages probabilities with weights chosen on out-of-fold data (RETFound 0.5, EfficientNet-B3 0.3, ConvNeXt-Small 0.2).

**Per-class test F1 (ensemble):** No DR 0.906 · Mild 0.726 · Moderate 0.762 · Severe 0.528 · Proliferative 0.839

### Key Findings

- **RETFound is the best single model** on the large leak-free dataset.
- **Combining models helps a little** (+0.01 macro-F1 over RETFound), but the gain is borderline in significance.
- **Severe DR remains the hardest grade:** missed Severe cases are mostly predicted as Moderate or Proliferative (one grade away).
- **Fair splitting matters:** duplicated retinas across splits make scores look better than they really are.

## How to Run

The notebooks are designed for **Kaggle** (GPU T4 / T4 x2, Internet on):

1. Open a notebook from the [Kaggle collection](https://www.kaggle.com/work/collections/19336612) and click **Copy & Edit**.
2. Attach the dataset (APTOS 2019 or Multi-Source Fundus).
3. For RETFound, add a Hugging Face token (`HF_TOKEN`) as a Kaggle secret; access to [`YukunZhou/RETFound_dinov2_meh`](https://huggingface.co/YukunZhou/RETFound_dinov2_meh) must be requested on Hugging Face.
4. Run notebooks in order. The ensemble notebook (6) needs the outputs of notebooks 4 and 5 attached as inputs.

**Main libraries:** PyTorch, timm, torchvision, scikit-learn, OpenCV, pandas, matplotlib, seaborn

## References

- APTOS 2019 Blindness Detection, Kaggle, 2019
- Zhou Y. et al. A foundation model for generalizable disease detection from retinal images (RETFound). *Nature*, 2023
- Oquab M. et al. DINOv2: Learning Robust Visual Features without Supervision, 2023
- Tan M., Le Q. EfficientNet: Rethinking Model Scaling for CNNs. *ICML*, 2019
- Liu Z. et al. A ConvNet for the 2020s. *CVPR*, 2022
- Datasets: EyePACS, DDR, IDRiD, Messidor

## Disclaimer

This project is for research and educational purposes only and is not a medical device. It should not be used for clinical diagnosis.
