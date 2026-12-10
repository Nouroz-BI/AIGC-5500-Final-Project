# Client brief and scope sign-off

**Sort or Escalate: Reliable Waste Classification Under a Laptop CPU Budget**

AIGC5500, MVPs; proposed December 3, 2026; final due December 13, 2026.

## Task and data

We will classify images into nine waste materials using RealWaste: 4,752 images, available from UCI under CC BY 4.0 (doi:10.24432/C5SS4G). Inputs will be resized to 64 × 64 pixels.

The planned training, holdout, validation and test sets contain 2,778, 473, 710 and 721 images. We will split each class 60%/10%/15%/remainder, rounding down with seed 2026. To study limited data, we will retain 120 Textile Trash training images and exclude the other 70 training images. Textiles will then represent 4.32% of training, with 31 holdout, 47 validation and 50 test images. This scarcity is deliberately introduced. We will confirm counts through a duplicate and leakage audit.

We will also audit low-contrast images across classes. Contrast is the standard deviation of grayscale pixels after resizing (Y = 0.299R + 0.587G + 0.114B). We will select the lowest 20% within each split, rounding down and breaking ties by image ID. This defines 142 planned validation images without using labels or predictions.

## Who the model serves

A waste-sorting operator will receive a material suggestion or a human-review request. Missing textiles could contaminate another stream. This classroom prototype will report its mistakes and operating costs.

## Budget (fixed before results)

| Constraint | Limit |
|---|---|
| Time per input | Median ≤25 ms; 95th percentile ≤50 ms |
| Model size | ≤50 MB of saved inference weights and buffers, including both models and router when deployed; decimal MB |
| Textile recall | ≥70% on validation; deferred textiles count as misses |

Benchmarks will use an Intel Core Ultra 7 155U, 32 GB RAM, Windows 11 Pro, one CPU thread and batch size 1. We will time decoded RGB to decision, including preprocessing but excluding disk access and human response, with 30 warm-ups and at least 300 inputs. These limits are targets.



## Planned components

We will adapt torchvision’s ResNet18_Weights.IMAGENET1K_V1 [1] through head-only training, low-rank adapters and full fine-tuning with depth-dependent learning rates, alongside a random-initialization control. A small conditional variational autoencoder will learn from training images only. We will compare generated textiles with equal numbers of repeated real textiles and no additions.

A policy-gradient router will choose a cheap CNN, adapted ResNet-18 or human review. Its reward starts at +1 for correct predictions, −2 for errors, −4 for missed textiles and −0.25 for review, minus 0.1 × latency/50 ms. We will charge for both models when both run and check excessive deferral. Policy fitting and calibration use holdout; model selection uses validation.

## What counts as done, and who owns what

Daniel Castillo: prepare shared data, tune the baseline, train the scratch CNN and test one training-recipe change.

Abhi Patel: compare the four adaptation settings and report training time and trainable parameters.

Bryan Jacome: compare the three augmentation conditions and check sample quality and memorization.

Nouroz Ali: compare the router with always-cheap, always-expensive, always-review, confidence-rule and oracle decisions.

Eric Ly: compare distillation with a labels-only student, test three quantization settings and run all CPU benchmarks.

Daniel Castillo: lead calibration, three corruption tests, explanation sanity checks, both-group audits, one mitigation, the model card and master notebook. Comparisons use seeds 0, 1 and 2, matched tuning effort, and individual results with mean and standard deviation. We will save checkpoints and run records, freeze choices, then evaluate the test set in one final campaign.

## The two risks most likely to stop us

1. Resizing may remove useful material details. If training-image checks and validation pilots show this, we will use 128 × 128 inputs consistently and rerun comparisons under the same budgets.

2. Generated textiles may be unrealistic or copied from training. We will inspect nearest training neighbors and downstream performance. If generation does not help, we will recommend the real-repeat or no-addition control and report why.

## Results against the budget (added at the end)

We will add results after evaluation and begin the full build only after approval.

[1] https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html

Dataset: https://archive.ics.uci.edu/dataset/908/realwaste
