# Adaptive Attention for Brain Tumour MRI Classification

**Quantifying Image Overlap and Preprocessing Sensitivity**

MATLAB code, trained models, image-level predictions and analysis code for a study of four-class brain tumour MRI classification (glioma, meningioma, pituitary tumour, no tumour).

<img src="Figures/Figure_1.svg" alt="Study design: data and audit, partition and training, overlap groups, questions" width="100%">

## What the study does

| Part | Content |
|---|---|
| Model | EfficientNet-B0 with Adaptive Attention: a gate weights an identity, a channel and a spatial branch for each image |
| Comparison | Eight models, five training runs each, on one fixed 70/15/15 split |
| Overlap audit | Each test image is a **copy** of a training image, a **near match**, or **clean** |
| External tests | BRISC (1,000 images) and BDNeuro-MRI (889 images), with the same audit |
| Functional tests | Gate switched off, resizing method changed, Grad-CAM maps checked by hiding image parts |

## Results

**Accuracy by overlap group, Adaptive Attention**

| Images | All | Copies | Near matches | Clean or no match |
|---|---:|---:|---:|---:|
| Internal, validation and test (979) | 94.9% | 100% | 95.2% | **93.6%** |
| BRISC (1,000) | 96.3% | 97.5% | 1 image | **95.8%** |
| BDNeuro-MRI (889) | 93.8% | 98.4% | 79.3% | **94.1%** |

On the 489 internal test images alone, accuracy is 97.1% (475 correct).

**Test accuracy over five runs (mean ± standard deviation, 489 images)**

| Model | Accuracy (%) |
|---|---:|
| EfficientNet-B0 + Adaptive Attention* | 96.56 ± 0.42 |
| EfficientNet-B0 + spatial attention | 96.40 ± 0.79 |
| EfficientNet-B0 + channel attention | 96.07 ± 0.88 |
| EfficientNet-B0 | 96.02 ± 0.50 |
| EfficientNet-B0 + CBAM | 95.78 ± 0.82 |
| ResNet50 | 90.89 ± 0.85 |
| GoogLeNet | 89.64 ± 2.34 |
| VGG16 | 71.78 ± 1.39 |

\* Trained with learning rate 1e-4 and batch size 16. All other models used 1e-3 and 32.

**Functional tests**

| Test | Result |
|---|---|
| Gate switched off (identity branch only) | 95.4% of 979 images, against 94.9% with the gate: no significant difference |
| Other resizing method, same model and images | Up to 9.0 points lower on clean images |

<img src="Figures/Figure_5.svg" alt="Accuracy by overlap group in three collections" width="520">

## Repository contents

| Folder | Content |
|---|---|
| [`Scripts/Attention_Layers_Scripts`](Scripts/Attention_Layers_Scripts) | The channel, spatial and Adaptive Attention layers |
| [`Scripts/Train_Scripts`](Scripts/Train_Scripts) | Data split and training of the eight models |
| [`Scripts/Evaluation_Scripts`](Scripts/Evaluation_Scripts) | Metrics, external evaluation and overlap audits |
| [`Scripts/Diagnostics_Scripts`](Scripts/Diagnostics_Scripts) | Checks written during development; not needed for the results |
| [`TrainedModels`](TrainedModels) | Five trained models, with checksums and test results |
| [`Reproduction`](Reproduction) | MATLAB and Python code and data that reproduce the numbers and all figures |
| [`Figures`](Figures) | Figures as SVG files and the LaTeX sources of the two block diagrams |
| [`Dataset_Structure`](Dataset_Structure) | Dataset sources, folder layout and split |

## How to use it

| Goal | What to run | Needs |
|---|---|---|
| Draw all figures | `make_all_figures` in `Reproduction/MATLAB` | MATLAB; no dataset, no toolbox |
| Recompute the numbers | [`Reproduction/README.md`](Reproduction/README.md) | Internal dataset, and Python or MATLAB |
| Train the models | Steps below | MATLAB R2026a, all toolboxes below, GPU, internal dataset |

**Toolboxes:** Deep Learning Toolbox, Image Processing Toolbox, Computer Vision Toolbox, and the MATLAB support packages for EfficientNet-B0, ResNet50, GoogLeNet and VGG16.

**Training**

1. Place the datasets in the repository folder as described in [`Dataset_Structure/README.md`](Dataset_Structure/README.md).
2. In MATLAB, open the repository folder and run `addpath(genpath(pwd))`.
3. Run `always_run_at_start_of_every_session`. It creates the fixed split with seed 42.
4. Run one script from `Scripts/Train_Scripts`. Set `runNumber` at the top of the script for each new run.
5. Run `compile_all_results` to compute means and standard deviations.

## Limitations

| Point | Consequence |
|---|---|
| No patient identifiers in the datasets | The split is by image. Accuracy on new patients is unknown |
| Near matches are found by similarity | They are candidates, not proof of a shared origin |
| Adaptive Attention used other training settings | Differences between models reflect the module and the settings together |
| Research code | Not for clinical use |

## Citation and contact

A manuscript is in preparation. Its reference will be added here. Until then, please cite this repository (see [`CITATION.cff`](CITATION.cff)).

**Mrityunjay Tiwari** · [GitHub](https://github.com/Sci-Mrityunjay-Tiwari) · [LinkedIn](https://www.linkedin.com/in/mrityunjay-tiwari-bb3767229/)

The code in `Reproduction` was written with the help of an AI assistant (Claude, Anthropic).

## Licence

Copyright © 2026 Mrityunjay Tiwari. All rights reserved.

Reviewers and readers may download and run the unmodified code only to verify the results of the associated paper. Any other use needs written permission. See [`LICENSE`](LICENSE). The datasets and the pretrained networks keep the licences of their providers.
