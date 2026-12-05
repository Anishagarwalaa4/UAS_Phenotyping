# UAS-Phenotyping

Multi-label crop anomaly detection on aerial farmland imagery, built by fine-tuning the Clay v1.5 geospatial foundation model. The project compares two ways of combining RGB and near-infrared (NIR) data: early fusion, where all four bands go into one encoder, and late fusion, where RGB and NIR go through separate encoders and are combined before the classifier.

This work was done in the SDSC Research Experience for High School Students (REHS) 2026 program, with mentors Dr. Mary Thomas and Dr. Mahidhar Tatineni. All training and evaluation ran on the SDSC Expanse supercomputer.

## Task

A 512×512 tile can contain any number of nine anomaly types, so the model makes nine independent yes/no predictions per tile:

double_plant, drydown, endrow, nutrient_deficiency, planter_skip, storm_damage, water, waterway, weed_cluster

## Data

The project uses the Agriculture-Vision 2021 dataset: aerial tiles of US farmland, each 512×512 pixels with red, green, blue and NIR bands at about 10 cm per pixel. Training uses the official train split (56,944 tiles) and evaluation uses the official validation split (18,334 tiles). The test split isn't used because its labels aren't included in the release.

The dataset isn't included here. You can get it from the [AWS Open Data Registry](https://registry.opendata.aws/intelinair_agriculture_vision/) or the [Agriculture-Vision GitHub page](https://github.com/SHI-Labs/Agriculture-Vision), under the Agriculture-Vision terms of use. The CSV files in `data/validation/` list each split's tiles and labels.

## Model

The encoder is Clay v1.5, a ViT-L (24 transformer blocks, 1024-dimensional embeddings, patch size 8) pretrained as a masked autoencoder on satellite and aerial imagery. Masking is turned off for fine-tuning.

Clay builds its patch embedding from each input band's wavelength, so the same pretrained weights work for 4-band, 3-band and 1-band inputs. Each branch passes Clay the band wavelengths (red 0.65, green 0.56, blue 0.48, NIR 0.842 µm), a ground sample distance of 0.1 m, and NAIP normalization statistics from Clay's metadata. Time and location are set to zero because the tiles have no timestamps or coordinates.

A 512×512 tile becomes a 64×64 grid of 4,096 patch tokens. The classifier scores every patch, then averages each class's 100 highest patch scores to get the tile score. This lets a small anomaly drive the prediction without being averaged away by the rest of the tile.

**Early fusion.** One Clay encoder takes all four bands, and a linear head (1024 → 9) scores each patch.

**Late fusion.** One Clay encoder takes RGB and a second takes NIR. Their patch tokens are concatenated per patch (2048 dimensions) before a linear head (2048 → 9).

## Training

Training runs in two phases:

1. The encoder is frozen and only the classification head trains, for up to 20 epochs at a learning rate of 1e-4.
2. The encoder is unfrozen and the whole model is fine-tuned for up to 80 epochs at a learning rate of 5e-7. Early fusion unfreezes all 24 blocks of its encoder. Late fusion unfreezes the last 12 blocks of each encoder, so both models train about 302 million parameters and the comparison stays fair.

The loss is asymmetric loss (Ridnik et al., 2021) with γ− = 4, γ+ = 0 and a probability margin of 0.05. It ignores negatives the model already scores near zero, so training focuses on confusions between similar classes instead of easy cases.

Other settings:

- AdamW (weight decay 0.01) with cosine annealing in each phase
- Batch size 16, split across two H100 GPUs with `nn.DataParallel`
- A weighted random sampler that draws tiles with rare classes more often (each class weighted by 1/√count)
- Random horizontal and vertical flips, and random rotations of up to ±90°
- Dropout 0.1 before the head
- Mixed precision and gradient clipping at 1.0
- The best checkpoint kept by validation loss, with early stopping after 5 epochs without improvement in phase 1 and 8 in phase 2
- Per-class decision thresholds chosen by searching 0.05 to 0.95 for the best F1 on the validation set

## Results

F1 per class on the validation split. In the reported runs, phase 2 early stopping triggered at epoch 44 for early fusion and epoch 40 for late fusion.

| Class | Early fusion | Late fusion |
|---|---:|---:|
| drydown | 0.939 | 0.868 |
| nutrient_deficiency | 0.852 | 0.797 |
| weed_cluster | 0.737 | 0.674 |
| double_plant | 0.634 | 0.641 |
| endrow | 0.478 | 0.504 |
| planter_skip | 0.683 | 0.588 |
| water | 0.942 | 0.945 |
| waterway | 0.491 | 0.437 |
| storm_damage | 0.061 | 0.071 |

| Average | Early fusion | Late fusion |
|---|---:|---:|
| Macro F1, 9 classes | 0.646 | 0.614 |
| Micro F1, 9 classes | 0.770 | 0.726 |
| Macro F1, without storm_damage | 0.720 | 0.682 |
| Micro F1, without storm_damage | 0.771 | 0.728 |

The validation split is also used for early stopping and for choosing the thresholds, so these scores are somewhat optimistic compared with a fully held-out test set.

Early fusion beats late fusion on every average and on six of the nine classes.

Storm damage is by far the weakest class, with only 356 training tiles and 89 validation tiles. The original Agriculture-Vision paper left it out of evaluation for the same reason, so the averages are reported both with and without it. The model usually mistakes storm damage for nutrient deficiency.

Most of the other errors come from a group of row-pattern classes (double_plant, endrow, planter_skip and weed_cluster) that the model mixes up. Some of this overlap is real: about a quarter of double-plant tiles also contain endrow. But comparing predictions with the true label co-occurrence shows the model predicts these pairs together more often than they actually appear.

## Repository layout

```
src/
  Tile.py        dataset, band loading, augmentation, sampler and DataLoaders
  Model.py       Clay encoder loading, early and late fusion models,
                 top-k patch pooling, freeze/unfreeze helpers
  Train.py       asymmetric loss, two-phase training, threshold tuning
                 and validation predictions
  train.sh       SLURM job script for Expanse
notebooks/
  Data.ipynb     data exploration and split creation
  Evaluate.ipynb per-class metrics and plots
data/
  validation/    train/val split label CSVs and saved predictions
  logs/          training logs and per-run accuracy CSVs
```

## Pretrained weights

The trained early and late fusion models and their threshold files are on Hugging Face: (https://huggingface.co/AnishAgarwalaa4/UAS_Phenotyper-clay/tree/main). The threshold files are required to reproduce the F1 scores above.

## Setup

The code ran on SDSC Expanse in a conda environment named `claymodel` with Python 3.11, PyTorch 2.4.0 and torchvision 0.19.0 (CUDA 12.1).

1. Create the environment from `environment.yml`.
2. Clone the Clay model repository into claymodel/, check out commit f14e698f3c237cabf8d28dec669a362d66625381, and install it with pip install --no-deps -e .. The --no-deps flag keeps pip from replacing the pinned PyTorch build.
3. Install `scikit-multilearn` with `pip install --no-deps scikit-multilearn`.
4. Download the Clay v1.5 checkpoint (`clay-v1.5.ckpt`) and set `CLAY_CKPT_PATH` in `Model.py`.
5. Download Agriculture-Vision 2021 and set `data_dir` in `Tile.py`.

## Running

Training takes the fusion mode (`early` or `late`) as its only argument. On Expanse, submit it from `src/`:

```
sbatch train.sh early
```

`train.sh` activates the `claymodel` environment and runs `python3 Train.py early`. It requests two H100 GPUs, 24 CPU cores and 192 GB of memory for up to 48 hours. Each run writes its best checkpoints and thresholds to `models/`, and its validation predictions to `data/validation/`.

## Acknowledgments

Thanks to Dr. Mary Thomas and Dr. Mahidhar Tatineni for mentorship, and to the San Diego Supercomputer Center for the REHS program and access to Expanse.

This project builds on:

- Clay Foundation Model: https://github.com/Clay-foundation/model
- Chiu et al., "Agriculture-Vision: A Large Aerial Image Database for Agricultural Pattern Analysis," CVPR 2020. https://arxiv.org/abs/2001.01306
- Ridnik et al., "Asymmetric Loss for Multi-Label Classification," ICCV 2021. https://arxiv.org/abs/2009.14119

## License

The code in this repository is released under the MIT License. See LICENSE.

The Agriculture-Vision dataset and the Clay model and weights are not part of this repository and remain under their own terms of use and licenses.
