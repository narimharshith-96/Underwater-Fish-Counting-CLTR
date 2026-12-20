# Underwater Fish Counting using CLTR (Fine-tuned Experimental Model)

## Project status
This repository contains an experimental, fine-tuned CLTR-based fish-counting
pipeline for the IOCFish5K dataset. It is a work in progress, not a claim of a
perfect or state-of-the-art model.

## Overview
The project adapts a transformer-based counting/localization pipeline to
underwater fish images. The workflow includes dataset preparation, model
fine-tuning, validation, test evaluation, and per-image prediction export.

## Repository contents
- `notebooks/CLTR_fine_tuned_best.ipynb`: Kaggle notebook used for dataset
  preparation, fine-tuning, and evaluation.
- `src/`: Place the CLTR source implementation used by the notebook here.
- `data/`: Dataset setup instructions only. The IOCFish5K dataset is not
  included.
- `results/`: Add verified metric summaries, training curves, and a small
  number of prediction visualizations.
- `checkpoints/`: Intentionally does not contain model weights by default.
  Large checkpoints should be shared through an approved external release
  or model hosting service, subject to dataset/model licensing.

## Current status and limitations
The model is fine-tuned on IOCFish5K using transfer learning. It should be
described as an experimental fine-tuned model. Results must be reported with
the exact split, threshold, metric implementation, and checkpoint used.
Do not describe it as perfect, production-ready, or state-of-the-art.

## Reproducing the workflow
The notebook was originally written for Kaggle. Before running it elsewhere:
1. Provide the CLTR source code and IOCFish5K dataset as notebook inputs.
2. Update `SOURCE_CODE_DIR` and `DATA_ROOT` to match the mounted paths.
3. Enable a compatible GPU.
4. Install the dependencies listed in `requirements.txt` without replacing
   the preinstalled PyTorch/CUDA stack unless necessary.
5. Run the notebook cells in order.
6. Preserve the best checkpoint and evaluate on validation/test splits using
   a documented threshold.

## Dataset
IOCFish5K is not included in this repository. Obtain it from its official
source and follow its access terms and license. Do not upload the dataset
without permission.

## Attribution
This project adapts the CLTR research implementation. Before publishing
source code, retain the original license and copyright notices, cite the
original paper/repository, and clearly identify project-specific changes.

## Results
Only add metrics after verifying the metric implementation and evaluation
protocol. Include the number of images, confidence threshold, and split.
