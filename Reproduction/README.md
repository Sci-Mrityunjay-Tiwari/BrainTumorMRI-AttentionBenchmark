# Reproduce the numbers and figures

| Folder | Content |
|---|---|
| `MATLAB` | Draws all figures; optionally runs the trained model again |
| `Python` | Repeats the complete re-analysis without MATLAB |
| `Data` | Image-level results of the study |

## MATLAB

**All figures (about 1 minute).** Open `Reproduction/MATLAB` in MATLAB and run

```matlab
make_all_figures
```

The new folder `figures_matlab` holds Figures 1 to 10, S1 to S3 and the graphical abstract as PDF, SVG and PNG.

**Numbers from the trained model (optional).** This needs Deep Learning Toolbox and the internal dataset in the folder `BrainTumorDataset` at the top of the repository. In the same folder, run

```matlab
addpath('../../Scripts/Attention_Layers_Scripts')
recompute_from_model('../../BrainTumorDataset', '../../TrainedModels/efficientnet_adaptive_attention_softmax.mat', ...
                     '../Data/split_manifest.csv', 'figure_data.mat', 'figure_data_matlab.mat')
make_all_figures('figure_data_matlab.mat', 'figures_from_my_model')
```

The script prints each result beside the stored value. The first lines must read 475 of 489 and 929 of 979.

**Status:** `make_all_figures.m` and `adaptive_head.m` were tested in GNU Octave 8.4. The part of `recompute_from_model.m` that loads the network has not been run in MATLAB yet.

## Python

Needs Python 3.12 or 3.13, about 5 GB of free memory and about 5 minutes. No GPU. Open a terminal in `Reproduction/Python`:

```
pip install -r requirements.txt
python reanalysis.py --dataset ../../BrainTumorDataset --models ../../TrainedModels --out my_results
python make_figures.py --results my_results --figures my_figures --svg my_svg
```

The first script must print `test confusion matrix equals the published one: True`. Then compare `my_results/results.json` with `../Data/results.json`.

`reanalysis.py` rebuilds the trained Adaptive Attention network from its `.mat` file and checks it against the stored confusion matrix before it computes anything else.

## Data

| File | Content |
|---|---|
| `Data/split_manifest.csv` | All 3,264 internal images: partition, hashes, overlap group, prediction |
| `Data/test_predictions.csv` | Predictions of four models for the 489 test images |
| `Data/results.json` | All re-analysis results |
| `MATLAB/figure_data.mat` | The same results for the MATLAB figures, with 108 image slices from the internal collection for Figures 9 and S3 |

The external results come from the confusion matrices that `evaluate_external_datasets.m`, `evaluate_overlap_controlled_external.m` and `evaluate_perceptual_sensitivity.m` produce in `Scripts/Evaluation_Scripts`. They are written in `reanalysis.py`.
