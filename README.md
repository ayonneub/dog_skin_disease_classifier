# Dog skin disease classification with a CNN ensemble

Six ImageNet-pretrained CNNs are fine-tuned with 10-fold cross-validation and
combined by soft voting and stacking to classify dog skin images into four
classes: bacterial dermatosis, fungal infection, hypersensitivity dermatitis
and healthy.

The training images include several augmented copies of each original photo,
so folds are split with `StratifiedGroupKFold` grouped by the original photo.
This keeps all copies of a photo in the same fold. Test images that come from
a photo already used in training are left out.

## Models
ConvNeXt-Tiny, EfficientNet-B0, EfficientNet-B2, MobileNetV3-Large, ResNet-34,
ResNet-50.

Each model is trained in two stages:
1. The backbone is frozen and the new classifier head is trained for 10
   epochs (Adam, lr 1e-3).
2. The whole network is fine-tuned for up to 30 epochs (AdamW, lr 1e-4,
   cosine schedule, early stopping with patience 7).

The loss is class-weighted cross-entropy.

The predictions of the six models are combined in two ways:
- **soft voting:** the average of the class probabilities
- **stacking:** a logistic regression trained on the out-of-fold
  probabilities

## Results

| Model | CV accuracy | CV macro F1 | Test accuracy | Test macro F1 |
|---|---|---|---|---|
| ConvNeXt-Tiny | 0.964 | 0.963 | 0.977 | 0.975 |
| EfficientNet-B0 | 0.959 | 0.957 | 0.989 | 0.988 |
| EfficientNet-B2 | 0.959 | 0.958 | 0.983 | 0.982 |
| MobileNetV3-Large | 0.963 | 0.962 | 0.983 | 0.982 |
| ResNet-34 | 0.951 | 0.950 | 0.983 | 0.983 |
| ResNet-50 | 0.956 | 0.955 | 0.983 | 0.982 |
| **Soft voting** | **0.973** | **0.972** | **0.989** | **0.988** |
| Stacking | 0.970 | 0.969 | 0.989 | 0.988 |

CV = out-of-fold predictions from 10-fold cross-validation.

More detail is in [`results/`](results): `metrics.csv` (including ROC-AUC),
classification reports, confusion matrices and ROC curves.

<p align="center">
  <img src="results/accuracy.png" width="600">
</p>

## Usage

```bash
git clone https://github.com/ayonneub/dog_skin_disease_classifier.git
cd dog_skin_disease_classifier
pip install -r requirements.txt
```

Images go in `data/` in ImageFolder format (`train/`, `valid/` and `test/`,
with one sub-folder per class).

Train the base models (10 folds × 6 models):
```bash
python train.py --gpu 0
```

Or run it in the background:
```bash
nohup python -u train.py --gpu 0 > train.log 2>&1 &
```

Combine the models and evaluate them:
```bash
python ensemble.py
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
data.py        data loading, augmentation and grouped folds
models.py      the six backbones with new classifier heads
train.py       k-fold training of the base models
ensemble.py    soft voting, stacking, metrics and figures
```
