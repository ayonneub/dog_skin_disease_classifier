# Dog skin disease classification with a CNN ensemble

Six ImageNet-pretrained CNNs are fine-tuned with 10-fold cross-validation and
combined by soft voting and stacking to classify dog skin images into four
classes: bacterial dermatosis, fungal infection, hypersensitivity dermatitis
and healthy.

The train and valid images are pooled and split into 10 stratified folds;
the test images are only used for the final evaluation. The images contain no
offline augmentation, so all augmentation is done on the fly during training.

## Models
ConvNeXt-Tiny, EfficientNet-B0, EfficientNet-B2, MobileNetV3-Large, ResNet-34,
ResNet-50.

Each model is trained in two stages:
1. The backbone is frozen and the new classifier head is trained for 10
   epochs (Adam, lr 1e-3).
2. The whole network is fine-tuned for up to 30 epochs (AdamW, lr 1e-4,
   cosine schedule, early stopping with patience 7).

The loss is class-weighted cross-entropy.

The predictions of the six models are combined in three ways:
- **soft voting:** the average of the class probabilities
- **stacking:** a logistic regression trained on the out-of-fold
  probabilities
- **weighted average:** one weight per model, chosen to minimise the
  out-of-fold log loss

`mc_dropout.py` also runs every fold model 30 times with dropout and
stochastic depth switched on (Monte Carlo dropout). The spread of these
predictions gives an uncertainty for each image, and the images the ensemble
gets wrong are saved to `results/failures/`.

## Baselines
Two newer models are trained on the same folds for comparison:
- **ViT-B/16**, fine-tuned with the same two-stage schedule as the CNNs
- **DINOv2 ViT-B/14** as a frozen feature extractor, with a logistic
  regression on its class-token features (`dinov2_probe.py`)

They are compared with the CNN ensembles in `results/`. In `results_all/`
they are also added to the ensembles (eight models).

## Results

| Model | CV accuracy | CV macro F1 | Test accuracy | Test macro F1 |
|---|---|---|---|---|
| ConvNeXt-Tiny | 0.723 | 0.690 | 0.695 | 0.652 |
| EfficientNet-B0 | 0.698 | 0.661 | 0.690 | 0.639 |
| EfficientNet-B2 | 0.682 | 0.651 | 0.700 | 0.661 |
| MobileNetV3-Large | 0.690 | 0.658 | 0.658 | 0.617 |
| ResNet-34 | 0.685 | 0.651 | 0.647 | 0.590 |
| ResNet-50 | 0.692 | 0.663 | 0.679 | 0.636 |
| **Soft voting** | **0.751** | **0.724** | **0.726** | **0.694** |
| Stacking | 0.745 | 0.716 | 0.705 | 0.665 |
| Weighted average + MC dropout | 0.739 | 0.710 | 0.716 | 0.684 |
| ViT-B/16 | 0.726 | 0.701 | 0.700 | 0.661 |
| DINOv2 + logistic regression | 0.668 | 0.628 | 0.632 | 0.582 |
| Soft voting, 8 models | 0.765 | 0.740 | 0.732 | 0.699 |
| Stacking, 8 models | 0.755 | 0.727 | 0.716 | 0.675 |
| Weighted average + MC dropout, 8 models | 0.748 | 0.720 | 0.711 | 0.676 |

CV = out-of-fold predictions from 10-fold cross-validation.

More detail is in [`results/`](results): `metrics_oof.csv` and `metrics_test.csv`
(balanced accuracy, precision, kappa, log loss, ROC-AUC), per-class F1, per-fold
accuracy, McNemar tests, training curves, stacking coefficients, confusion
matrices and ROC curves.

<p align="center">
  <img src="results/accuracy.png" width="600">
</p>

## Usage

```bash
git clone https://github.com/ayonneub/dog_skin_disease_classifier.git
cd dog_skin_disease_classifier
pip install -r requirements.txt
```

The images are in `data/` in ImageFolder format (`train/`, `valid/` and `test/`,
with one sub-folder per class). See `data/README.md` for where they come from.

Train the base models (10 folds × 6 models):
```bash
python train.py --gpu 0
```

Or run it in the background:
```bash
nohup python -u train.py --gpu 0 > train.log 2>&1 &
```

Baselines:
```bash
python train.py --models vit_b_16 --gpu 0
python dinov2_probe.py --gpu 0
```

Combine the models and evaluate them:
```bash
python ensemble.py --baselines vit_b_16 dinov2_vitb14
```

Weighted average, MC dropout, uncertainty and failed images:
```bash
python mc_dropout.py --gpu 0
```

With the baselines inside the ensembles:
```bash
M="convnext_tiny efficientnet_b0 efficientnet_b2 mobilenet_v3 resnet34 resnet50 vit_b_16 dinov2_vitb14"
python ensemble.py --models $M --results results_all
python mc_dropout.py --models $M --results results_all --gpu 0
```

Checkpoints and predictions are saved in `outputs/`; metrics and figures in
`results/`. If training stops, run the same command again and it will continue
from the last finished fold.

Options for `train.py`:
- `--models`: train only some backbones, e.g. `--models resnet50 convnext_tiny`
- `--folds`: number of folds (default 10)
- `--epochs`: maximum number of fine-tuning epochs (default 30)
- `--data`: data folder (default `data`)
- `--out`: output folder (default `outputs`)

## Files
```
data.py        data loading, augmentation and folds
models.py      the six backbones and ViT-B/16 with new classifier heads
train.py       k-fold training of the base models
ensemble.py    soft voting, stacking, metrics, statistical tests and figures
mc_dropout.py  weighted average, MC dropout uncertainty and failed images
dinov2_probe.py  DINOv2 features with a logistic regression
```
