# Adaptation (notebook 02) run guide

> **Historical run record.** This document describes the component at the time of development. For the submitted results, environment and run order, use the [current guide](../README.md).

Owner: Abhi Patel. Code: `src/adaptation_models.py`, `src/adaptation.py`,
`src/adaptation_plots.py`. Tests: `tests/test_adaptation.py` (13 CPU tests on constructed images).

## Run

1. Get the frozen handoff (`manifest.csv`, `metadata.json`) and raw images as in the team quickstart.
2. Select the project `.venv` kernel, with internet access for the first run (torchvision
   downloads `ResNet18_Weights.IMAGENET1K_V1`, about 45 MB, and verifies its hash).
3. Run `notebooks/02_adaptation.ipynb` top to bottom. It performs 16 fits: two seed-0 learning
   rates for each of four conditions, then seeds 1 and 2 at the selected rate.
4. Runs are cached under `results/adaptation/study_<id>/` and verified by checksum on re-run.
   Checkpoints go to `checkpoints/adaptation/` (about 45 MB each, ignored by Git).
5. Commit the CSV/JSON/figure evidence under `results/adaptation/`; share
   `checkpoints/adaptation/handoff_<id>.zip` with teammates outside Git.

## Conditions

| Condition | Trainable | Notes |
|---|---|---|
| `head_only` | 4,617 head parameters | backbone and its BatchNorm statistics frozen |
| `low_rank_adapters` | rank-8 updates on 16 residual 3x3 convs + head | backbone frozen; adapters fold into plain convs |
| `full_depth_dependent` | all 11,181,129 | LR multipliers: head 1, layer4 0.5 ... stem 0.03125 |
| `random_init_control` | all 11,181,129 | same network and recipe, no pretrained weights, one LR group |

Protocol equals foundations: AdamW, LR {0.001, 0.0003}, weight decay 0.01, batch 64, clip 1.0,
10 epochs, warm-up then cosine, validation-only selection. Inputs keep the frozen 64 x 64
pipeline; a fixed in-model layer converts team normalization to ImageNet statistics.

## Handoff to teammates

```python
from src.adaptation import load_adaptation_checkpoint
model, payload = load_adaptation_checkpoint(path, expected_sha256, device = 'cpu', merge = True)
```

`merge = True` folds adapters into plain convolutions, which is the form to benchmark, quantize
or distil. Registry: `checkpoint_registry.csv`, with `serialized_state_mb` and `deployable_state_mb`.
Holdout and validation predictions are row-aligned with stable image IDs in each run folder.

## Not claimed

No test evaluation, no CPU latency (Eric's common benchmark) and no deployment verdict.
