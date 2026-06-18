# Learning Lightning

![Learning Lightning hero](assets/learning-lightning-hero.png)

Learning Lightning is a compact CIFAR-10 image-classification experiment built to learn
the practical pieces of modern PyTorch training: a `LightningDataModule`, a
`LightningModule`, checkpointing, Weights & Biases logging, and sweep-based
hyperparameter exploration.

The project trains a ResNet-18-style classifier from scratch on CIFAR-10 and logs both
metrics and validation-image predictions to W&B so model behavior can be inspected while
training.

## What it does

- Downloads and prepares CIFAR-10 with train/validation/test splits
- Applies data augmentation to the training split
- Trains a ResNet-18 classifier with PyTorch Lightning
- Logs training loss, validation loss, validation accuracy, and sample predictions
- Supports W&B sweeps through [`sweep.yaml`](sweep.yaml)
- Includes the original experiment report as [`wandb_report.pdf`](wandb_report.pdf)

## Why it matters

Deep learning projects often become hard to compare once experiments multiply. This repo
keeps the training loop small while introducing the habits that matter later: clean data
modules, explicit hyperparameters, repeatable sweeps, checkpoints, and experiment
tracking.

It is best read as a learning project and reference implementation, not as a production
CIFAR-10 benchmark.

## Project map

| Path | Purpose |
|---|---|
| [`train.py`](train.py) | Model definition, Lightning module, training loop, W&B logger |
| [`dataloader.py`](dataloader.py) | CIFAR-10 Lightning data module and transforms |
| [`sweep.yaml`](sweep.yaml) | W&B sweep configuration for learning rate, batch size, epochs, and optimizer |
| [`wandb_report.pdf`](wandb_report.pdf) | Exported experiment report |
| [`assets/`](assets/) | README presentation assets |

## Limitations

- There is no pinned dependency file yet, so exact environment reproduction depends on
  installing compatible current versions.
- CIFAR-10 is downloaded at runtime into `./data`.
- W&B logging requires an authenticated W&B account unless you change the logger setup.
- The sweep configuration is preserved as originally written; review the metric goal
  before launching a long sweep.
- There is no formal test suite in this repository.

## Run locally

<details>
<summary><strong>Install dependencies</strong></summary>

Create a Python environment and install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision lightning torchmetrics torchinfo wandb
```

Log in to W&B if you want online experiment tracking:

```bash
wandb login
```

</details>

<details>
<summary><strong>Train the baseline model</strong></summary>

```bash
python train.py
```

The first run downloads CIFAR-10 into `./data`. Training logs are written through the
W&B logger, and checkpoints are managed by Lightning.

</details>

<details>
<summary><strong>Run the sweep</strong></summary>

```bash
wandb sweep sweep.yaml
wandb agent <SWEEP_ID>
```

Replace `<SWEEP_ID>` with the ID printed by W&B after creating the sweep.

</details>

## Related report

The original W&B report is available online:
[Image classification using PyTorch Lightning and W&B](https://wandb.ai/thecr7guy3/Learnin_lightnin/reports/Image-classification-using-PyTorch-Lightning-and-Wandb--Vmlldzo1OTY4MDM1)

## Author

Created by [Maniraj Sai Adapa](https://github.com/thecr7guy2).
