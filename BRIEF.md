# Client brief and scope sign-off

**Sort or Escalate: Reliable Waste Classification Under a Laptop CPU Budget**

AIGC5500, MVPs; proposed December 3, 2026; final due December 13, 2026.

## Task and data

We will classify images into nine waste materials using RealWaste: 4,752 images, available from UCI under CC BY 4.0 (doi:10.24432/C5SS4G). Inputs will be resized to 64 × 64 pixels.

The planned training, holdout, validation and test sets contain 2,778, 473, 710 and 721 images. We will split each class 60%/10%/15%/remainder, rounding down with seed 2026. To study limited data, we will retain 120 Textile Trash training images and exclude the other 70 training images. Textiles will then represent 4.32% of training, with 31 holdout, 47 validation and 50 test images. This scarcity is deliberately introduced. We will confirm counts through a duplicate and leakage audit; any change will be documented before comparisons.

We will also audit low-contrast images across classes. Contrast is the standard deviation of grayscale pixels after resizing (Y = 0.299R + 0.587G + 0.114B). We will select the lowest 20% within each split, rounding down and breaking ties by image ID. This defines 142 planned validation images without using labels or predictions.

## Who the model serves

A waste-sorting operator will receive a material suggestion or a human-review request. Missing textiles could contaminate another stream. This classroom prototype will report its mistakes and operating costs.

## Budget (fixed before results)

| Constraint | Limit |
|---|---|
| Time per input | Median ≤25 ms; 95th percentile ≤50 ms |
| Model size | ≤50 MB of saved inference weights and buffers, including both models and router when deployed; decimal MB |
| Textile recall | ≥70% on validation; deferred textiles count as misses |

Benchmarks will use an Intel Core Ultra 7 155U, 32 GB RAM, Windows 11 Pro, one CPU thread and batch size 1. We will time decoded RGB to decision, including preprocessing but excluding disk access and human response, with 30 warm-ups and at least 300 inputs. These budgets are fixed before results and will not be relaxed.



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

## Instructor approval and required clarifications (December 4, 2026)

The instructor approved this scope and its budgets, including the deliberate textile training cap and label-free lowest-20% contrast group. These clarifications implement the conditions of that approval; they do not relax the budget. The submitted scope is preserved in `docs/scope_submitted_2026-12-03.md`.

- **Fixed budget:** median latency ≤25 ms; p95 ≤50 ms; total serialized inference weights and buffers ≤50 decimal MB; validation textile recall ≥70%. If a candidate misses a constraint, report it and make the ship/do-not-ship decision against the unchanged limits. Deferred textiles count as misses.
- **Resolution decision before comparisons:** run matched validation pilots at 64 and 128 pixels, using the scratch CNN, seed 0, AdamW at 0.001, batch 64 and three epochs. Keep 64 unless 128 improves validation macro F1 by at least 0.03, does not lower validation textile recall, and finishes its three-epoch GPU pilot within 180 seconds. Save metrics, time, device and code/config hashes for both pilots. Write the selected resolution and observed evidence here BEFORE any main comparison. Test predictions are prohibited in pilots. All comparisons, the generator and group definitions then use the selected resolution. Pilot evidence and the final resolution are not yet available; comparison runs are blocked until recorded.
- **Uncertainty and group audits:** for every seed 0, 1 and 2, report textile recall with a 95% Wilson interval and its numerator/denominator. Textile false-positive rate uses non-textiles as negatives. Within low-contrast and remaining images, report one-vs-rest recall and false-positive rate for each material, with counts and undefined denominators marked null. Report seed spread separately; do not pool repeated predictions on the same images as independent observations.
- **Reward fixed before policy training:** +1 correct; −2 ordinary error; −4 missed textile (replaces −2); −0.25 human review; subtract 0.1 × measured latency / 50 ms. Charge both models when both execute. No policy reward retuning after results. Report cheap/ResNet-18/review rates for every policy and seed. Flag ≥95% use of any action or >50% review as collapse/excessive deferral diagnostics; show reward, coverage and recall alongside rates. Diagnose failures instead of changing reward.
- **Workload:** Daniel retains Sections 1 and 6 and the master notebook. The team accepted this allocation; members support audits for their components and provide compatible outputs. Each member remains accountable for their owned piece and meaningful commits.
- **Deadline:** Daniel checked Blackboard on December 7 and confirmed Sunday, December 13, 2026. Exact submission time must still be read from Blackboard; no time is assumed.
- **Sign correction:** the error reward is minus two (−2). The PDF and Markdown must be read consistently; only BRIEF.md needs updating under the instructor's reply.

Resolution evidence will be added as required above before comparison runs; after that correction is complete, freeze the brief except for final results. No model results have been generated yet.

<!-- preparation-evidence:start -->
## Preparation evidence recorded before main comparisons

The proposed counts above are retained as historical planning values. The observed counts below follow the same split proportions and textile cap after documented duplicate exclusions; budgets and rewards are unchanged.

| Split | Observed images |
|---|---:|
| train | 2778 |
| holdout | 473 |
| val | 710 |
| test | 720 |

Selected resolution: **64 × 64**.
Manifest SHA-256: `ad533ed0c4e54cd31789b13ce265cbe0db9ca4b95600198397e30331c9cf3213`.
Source archive SHA-256: `1ede08b32358ee62065bcc1c8cb47a2ece04e8dff5b1fb53342bb8750895b2f3`.

| Pilot size | Best validation macro F1 | Textile recall | Epoch-loop seconds |
|---|---:|---:|---:|
| 64 | 0.480258 | 0.021277 | 60.126 |
| 128 | 0.465679 | 0.000000 | 91.493 |

Resolution rule and evidence: `results/resolution_pilots/ab40c29ef66fac3a/decision.json`.
Duplicate audit coverage: 6 reviewed pairs; 442 dHash candidates. Unreviewed candidates are unknown. Exact pixel groups were checked across the inventory; no exhaustive claim about visual duplicates is made.
<!-- preparation-evidence:end -->

## Final results against the approved budget · December 13, 2026

| Candidate | Mean textile recall | Minimum recall | State MB | Worst median ms | Worst p95 ms | Evidence | Seeds passing |
|---|---:|---:|---:|---:|---:|---|---:|
| Weighted FP32 | 78.72% | 76.60% | 44.81 | 17.76 | 27.50 | Full reference validation | 3/3 |
| Pooled MLP | 14.89% | 12.77% | 0.40 | 1.20 | 1.80 | MSI recall and reference subset timing | 0/3 |
| Scratch CNN | 12.77% | 8.51% | 0.39 | 4.21 | 5.34 | MSI recall and reference subset timing | 0/3 |
| CNN without warm-up | 12.77% | 8.51% | 0.39 | 3.96 | 5.62 | MSI recall and reference subset timing | 0/3 |
| Head only | 45.39% | 44.68% | 44.81 | 19.94 | 23.13 | MSI recall and reference subset timing | 0/3 |
| Low-rank adapters | 62.41% | 57.45% | 44.81 | 7.90 | 9.26 | MSI recall and reference subset timing | 0/3 |
| Full FP32 | 72.34% | 65.96% | 44.81 | 8.84 | 10.48 | MSI recall and reference subset timing | 2/3 |
| Random ResNet-18 | 39.72% | 36.17% | 44.81 | 9.05 | 10.60 | MSI recall and reference subset timing | 0/3 |
| Labels only | 12.77% | 8.51% | 0.39 | 4.37 | 5.84 | MSI recall and reference subset timing | 0/3 |
| Distilled student | 0.00% | 0.00% | 0.39 | 4.58 | 7.74 | MSI recall and reference subset timing | 0/3 |
| Dynamic INT8 | 72.34% | 65.96% | 44.71 | 8.92 | 12.07 | MSI recall and reference subset timing | 2/3 |
| INT8 per channel | 71.63% | 65.96% | 11.32 | 3.41 | 4.00 | MSI recall and reference subset timing | 2/3 |
| INT8 per tensor | 67.38% | 63.83% | 11.23 | 2.94 | 4.11 | MSI recall and reference subset timing | 1/3 |
| No additions | 12.77% | 8.51% | n/a | n/a | n/a | Reference cost unverified | n/a |
| Repeat real | 36.88% | 34.04% | n/a | n/a | n/a | Reference cost unverified | n/a |
| Generated | 21.28% | 19.15% | n/a | n/a | n/a | Reference cost unverified | n/a |
| Weighted CNN | 21.99% | 19.15% | n/a | n/a | n/a | Reference cost unverified | n/a |
| Always CNN | 12.77% | 8.51% | n/a | n/a | n/a | Reference cost unverified | n/a |
| Always ResNet | 72.34% | 65.96% | n/a | n/a | n/a | Reference cost unverified | n/a |
| Always review | 0.00% | 0.00% | n/a | n/a | n/a | Reference cost unverified | n/a |
| Confidence rule | 72.34% | 65.96% | n/a | n/a | n/a | Reference cost unverified | n/a |
| Learned router | 72.34% | 65.96% | n/a | n/a | n/a | Reference cost unverified | n/a |
