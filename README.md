# Dog Skin Disease Classifier: CNN Ensemble

Classifies photos of dog skin into four classes with an ensemble of six
ImageNet-pretrained CNNs, combined by **soft voting** and **stacking**.
Cross-validation is **grouped by original photo**, so augmented copies of the
same photo never end up in both the training and the validation data.

## Classes
| ID | Condition | Description |
|----|-----------|-------------|
| 0 | Bacterial Dermatosis | Pustules, crusts, hot spots |
| 1 | Fungal Infection | Circular patches, hair-loss rings |
| 2 | Healthy | Normal skin and coat |
| 3 | Hypersensitivity Dermatitis | Redness, hives, swelling |

## Results
Grouped 10-fold cross-validation on 4,218 train+valid images (1,624 original
photos), and an independent test set of 176 images.

| Model | OOF accuracy | OOF macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|---|
| **Soft voting (6 CNNs)** | **0.9725** | **0.9716** | **0.9886** | **0.9880** |
| Stacking (logistic regression) | 0.9701 | 0.9693 | 0.9886 | 0.9880 |
| ConvNeXt-Tiny | 0.9637 | 0.9630 | 0.9773 | 0.9753 |
| MobileNetV3-Large | 0.9633 | 0.9624 | 0.9830 | 0.9824 |
| EfficientNet-B2 | 0.9587 | 0.9575 | 0.9830 | 0.9817 |
| EfficientNet-B0 | 0.9585 | 0.9574 | 0.9886 | 0.9880 |
| ResNet-50 | 0.9559 | 0.9547 | 0.9830 | 0.9817 |
| ResNet-34 | 0.9509 | 0.9496 | 0.9830 | 0.9825 |

- **Both ensembles beat every single model in cross-validation.** Soft voting
  made 116 out-of-fold errors, against 153 for the best single CNN (24% fewer).
- **The test set is small.** On 176 images the top methods differ by at most
  one or two images, so the cross-validation (OOF) numbers are the more
  reliable comparison.

All metrics, reports and plots are in [`results/`](results/):
`metrics_summary.csv`, `classification_reports.txt`, confusion matrices
(`cm_*.png`), ROC curves (`roc_*.png`), `model_comparison.png`,
`per_fold_accuracy.png`, `training_curves_*.png`,
`oof_correctness_correlation.png` and `stacking_coefficients.png`.

## Method
1. **Data:** the train and valid images are pooled. Images are grouped by their
   original photo (Roboflow names augmented copies `<photo>_jpg.rf.<hash>.jpg`).
2. **Folds:** `StratifiedGroupKFold` (10 folds) keeps every copy of a photo in
   the same fold and keeps the class balance equal across folds.
3. **Base models:** ConvNeXt-Tiny, EfficientNet-B0/B2, MobileNetV3-Large,
   ResNet-34/50, each trained in two phases:
   - **Phase 1:** classifier head only (10 epochs, Adam, lr 1e-3).
   - **Phase 2:** full network (up to 30 epochs, AdamW, lr 1e-4, cosine decay,
     early stopping with patience 7).

   Training also uses class-weighted cross-entropy and image augmentation
   (crop, flip, rotation, colour jitter).
4. **Out-of-fold predictions:** every image is predicted by the model that did
   not see its photo. Test predictions are averaged over the 10 fold models.
5. **Ensembles:**
   - **Soft voting:** the average of the six models' class probabilities.
   - **Stacking:** a logistic regression trained on the 24 out-of-fold
     probabilities (6 models × 4 classes). It is evaluated with grouped CV as
     well.
6. **Test set:** test images whose original photo also appears in train/valid
   are removed (`--drop-test-overlap`, 4 images; see
   `results/test_overlap.txt`).

## Project structure
```
dog_skin_classifier/
├── configs/config.py     # paths and settings for train.py
├── utils/
│   ├── model.py          # model factory (6 backbones)
│   ├── engine.py         # training / validation loops, early stopping
│   ├── dataset.py        # data loading for train.py
│   └── evaluate.py       # plots and reports for train.py
├── ensemble.py           # k-fold ensemble pipeline (main script)
├── run_ensemble.sh       # runs ensemble.py in the background with nohup
├── ensemble.ipynb        # original exploration notebook
├── train.py              # train a single model
├── test.py               # evaluate a single model checkpoint
├── predict.py            # predict on new images
├── results/              # final metrics and plots
└── requirements.txt
```

## Setup
```bash
pip install -r requirements.txt
```

The dataset is not included in this repository. Put it next to the project
folder:
```
datasets/dog_skin_disease/
├── train/<class name>/*.jpg
├── valid/<class name>/*.jpg
└── test/<class name>/*.jpg
dog_skin_classifier/      <- this repository
```
or pass another location with `--data-dir`.

## Running the ensemble
```bash
# quick check that everything works (about 2 minutes on a GPU)
python ensemble.py --smoke-test --gpu 0

# full run in the background
./run_ensemble.sh --gpu 0 --drop-test-overlap
tail -f logs/ensemble_*.log

# rebuild metrics and plots from finished predictions (no training)
python ensemble.py --eval-only --drop-test-overlap
```

Useful options:

| Option | Default | Meaning |
|---|---|---|
| `--gpu` | `0` | GPU index |
| `--models` | all six | e.g. `--models resnet50 convnext_tiny` |
| `--n-splits` | `10` | number of folds |
| `--out-dir` | `outputs_kfold_grouped` | where checkpoints, predictions and plots go |
| `--drop-test-overlap` | off | drop test images that share a photo with train/valid |
| `--eval-only` | off | skip training |

A full run takes about 5 hours on one A100 GPU. If it stops, run the same
command again: finished folds are skipped.

## Single-model training
```bash
python train.py --model resnet50
python test.py --checkpoint outputs/best_model.pth
python predict.py --image /path/to/dog_photo.jpg
```
