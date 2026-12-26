# Trained models

All models take images of 224 × 224 × 3 pixels and return the classes in the order glioma, meningioma, no tumour, pituitary tumour. The test set has 489 images.

| File | Model | Correct | Test accuracy | Used in the paper for |
|---|---|---:|---:|---|
| `efficientnet_adaptive_attention_softmax.mat` | EfficientNet-B0 + Adaptive Attention | 475 | 97.14% | All main results |
| `efficientnet_sp_only_braintumor.mat` | EfficientNet-B0 + spatial attention | 467 | 95.50% | Paired comparison |
| `efficientnet_ch_only_braintumor.mat` | EfficientNet-B0 + channel attention | 457 | 93.46% | Paired comparison |
| `googlenet_braintumor.mat` | GoogLeNet | 452 | 92.43% | Paired comparison |
| `resnet50_braintumor.mat` | ResNet50 | 446 | 91.21% | Not used: the file holds no image-level predictions |

Each file is one training run, so its accuracy differs from the mean of five runs in the main README.

**Loading a model.** Add the attention layers to the path first:

```matlab
addpath('Scripts/Attention_Layers_Scripts')
S = load('TrainedModels/efficientnet_adaptive_attention_softmax.mat');
net = S.netAdaptiveTrained;
```

## Weights that are not included

| Model | Reason |
|---|---|
| EfficientNet-B0, EfficientNet-B0 + CBAM | The files stored here before came from training that did not run to the end |
| First Adaptive Attention model (1 November 2026) | It was trained without the softmax layer, so its loss was not valid |
| VGG16 | Not uploaded |

The earlier files remain in the Git history (commit `13fe29a`).

## Checksums (SHA-256)

```
a25a054cbedd900e4d17160cb512fcb27640e2fcf7f6430da8c34e1a48e9bfb4  efficientnet_adaptive_attention_softmax.mat
417261d37d1aa2647cfc29b795b6e00ade0983f63d2390e76e9254b4573c248c  efficientnet_ch_only_braintumor.mat
c8d09fa68e2a89c2ad96e6d636025cfabfa2cd07d650690ecec4f86dfc91adc6  efficientnet_sp_only_braintumor.mat
53d09c7b71425314c2dbff9ab95f313057e575d3feecf28846d3953f315ee69a  googlenet_braintumor.mat
4f5f404ea3a8fdf2881e62fbc2efb2a5312618a0fa2453befa0e2d94aefe4499  resnet50_braintumor.mat
```
