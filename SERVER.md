# RRN PlantSeg Server Workflow

This repository is adapted for Linux server execution with a single RTX 4090, CUDA 11.8, Python 3.10, and Miniconda.

## Prerequisites

- Linux with a working NVIDIA driver for CUDA 11.8
- Miniconda
- A sibling dataset directory named `plantseg`

## Environment

1. Create a conda environment from `environment.linux-4090.yml`.
2. Activate the environment.
3. Verify that TensorFlow can see the GPU before training.

## Data Preparation

Build `plantseg` batches before training. The builder reads `../plantseg/main.json`, uses `caption[3]`, creates `plantseg/train_batch`, `plantseg/val_batch`, `plantseg/test_batch`, and writes `data/vocabulary_plantseg.txt`.

## Training

Training uses `main_convlstm_p543.py` and automatically downloads the official `deeplab_resnet_init.ckpt` backbone if it is missing.

- Default epochs: `50`
- Model selection: best validation foreground IoU
- Output directory: pass a checkpoint directory with `-f`

## Final Evaluation

Run the test mode against the best checkpoint recorded during training.

Outputs:

- aggregate metrics JSON with `IoU`, `Dice`, `Recall`, `mIoU`, `mACC`
- predicted masks under `results/`, matching the ground-truth mask relative paths and using single-channel `0/255` PNG format

## Notes

- DenseCRF is optional and not required for the server delivery path.
- The `plantseg` dataset, downloaded weights, generated batches, checkpoints, and results stay outside Git history.
