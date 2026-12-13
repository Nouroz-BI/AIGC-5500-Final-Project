# Model card for the weighted RealWaste ResNet-18

**Recommendation** — Use for a supervised classroom trial. A sorting operator receives one material suggestion and checks it before moving the item. Keep manual review available, especially when lighting, contrast or image quality is poor. We have no field safety evidence for autonomous sorting, hazardous-waste screening or unfamiliar waste streams.

## Data and coverage

[UCI RealWaste](https://doi.org/10.24432/C5SS4G) contains 4,752 photographs in nine material classes. We excluded one repeated photograph after reviewing six of 442 hash candidates. We then withheld 70 allocated training textiles to simulate scarcity. The remaining 4,681 active examples use one stratified split with seed 2026. Each contrast group contains the lowest fifth by standard deviation of grayscale intensity at 64 × 64 pixels, rounded down within split, with image ID breaking ties.

| Split | Total | Textile Trash | Low contrast |
|---|---:|---:|---:|
| Training | 2,778 | 120 | 555 |
| Holdout | 473 | 31 | 94 |
| Validation | 710 | 47 | 142 |
| Test | 720 | 50 | 144 |

Residual visual duplicates may remain. The dataset cannot establish performance at another site, on moving belts, in clutter or under new cameras.

## Model and decision

The 11,181,129-parameter FP32 ResNet-18 uses torchvision ImageNet-1K V1 initialization and a nine-class head. Inputs use the shared training-only statistics and the model's conversion to ImageNet normalization. We fine-tuned for ten epochs using AdamW, batch 64, a head learning rate of 0.001 and progressively lower rates toward the stem. The [adaptation records](results/adaptation/study_97fb2041c7d85535/) document selection.

For seeds 0, 1 and 2 the holdout temperatures were 2.030, 2.001 and 1.860. Divide logits by the temperature, apply softmax and use a multiplier of 5/3 on the textile score to select the label. This reflects the relative reward for recovering a textile miss versus a typical error. The scaled score used for ranking is not a probability. No router, ensemble or test-selected seed enters this recommendation.

## Performance

Results list seeds 0, 1 and 2 in that order. Counts are correct classifications over identical image sets for each run. The textile metric is recall. Each contrast row covers all materials unless marked textile.

| Measure | Validation | Frozen test |
|---|---|---|
| Accuracy | 81.83%, 80.99%, 82.82% | 83.47%, 80.69%, 84.17% |
| Macro F1 | 82.47%, 81.99%, 83.10% | 83.75%, 81.35%, 84.05% |
| Textile hits | 36, 39, 36 of 47 | 37, 39, 39 of 50 |
| Mean textile recall ± sample SD | 78.72% ± 3.69 pp | 76.67% ± 2.31 pp |
| Low contrast correct | 120, 121, 120 of 142 | 122, 128, 128 of 144 |
| Other contrast correct | 461, 454, 468 of 568 | 479, 453, 478 of 576 |
| Low contrast textile hits | 3, 4, 3 of 5 | 2, 3, 4 of 6 |
| Other contrast textile hits | 33, 35, 33 of 42 | 35, 36, 35 of 44 |

The [test results](results/final_test/frozen_weighted_d4a13f913378/per_seed_metrics.csv) give mean accuracy 82.78% and macro F1 83.05%. Mean test accuracy was 87.50% in low contrast and 81.60% elsewhere. Within textiles the order reversed, at 50.00% and 80.30% recall respectively. Six difficult positives cannot establish a stable subgroup gap. The 95% Wilson intervals for total test textile recall span 60.45–84.13% for seed 0 and 64.76–87.25% for seeds 1 and 2. All extend below 70%.

## Cost

[Six reference measurements](results/trust/reference_weighted_20261213T082037Z/benchmark_repeats.csv) used Windows 11, Intel Core Ultra 7 155U, 32 GB RAM, PyTorch 2.9.1 CPU, one thread and batch one. Each process ran 30 warm-ups and 300 timed inputs from decoded RGB through decision. Mean median was 10.00 ms, mean p95 12.86 ms. Worst median was 17.76 ms and worst p95 27.50 ms. The serialized state used 44.81 decimal MB per seed, the artifact about 44.91 MB and peak process RSS 272.63 MB. Disk reads, decoding and human response were outside the timer.

## Calibration, robustness and explanation

Mean expected calibration error across 15 equal-width bins fell from 11.15% to 3.95% on validation and from 11.13% to 3.30% on test. Positive temperature scaling preserves argmax. The separate textile weight increased validation recall from 72.34% to 78.72% and false-positive rate from 1.11% to 1.56%. Across three runs we gained nine textile hits and nine false alarms. The low-contrast textile counts did not improve.

In the [original validation stress study](results/trust/study_018c41c15ce356ff/validation_metrics.csv), weighted accuracy averaged 81.88% on clean images, 65.92% with dimming, 63.80% with blur and 42.35% with added noise. Noise reduced mean textile recall to 25.53%. These are development measurements at one severity each. Median input-gradient correlations after weight randomization were 0.034, 0.016 and −0.026 across four examples per seed. The maps depend on model weights. They cannot establish that the model identified fabric rather than background.

## Before any field trial

Collect independent site images with more difficult textiles, agree on acceptable false alarms with operators and measure end-to-end workload on the actual hardware. A weighted INT8 alternative would need its own validation and a fresh independent evaluation. Preserve the [frozen evaluation record](results/trust/final_candidate_freeze.json).
