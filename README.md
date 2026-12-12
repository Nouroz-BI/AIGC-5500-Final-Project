# Sort or Escalate: Reliable Waste Classification Under a Laptop CPU Budget

- **Course:** AIGC 5500 - Advanced Deep Learning
- **Institution:** Humber College
- **Team:** MVPs
- **Data preparation and foundations owner:** Daniel Alejandro Castillo Martin

## Project overview

This project classifies RealWaste images into nine material categories and studies when a waste-sorting operator should receive a model prediction or a request for human review. We compare a simple baseline, a CNN trained from scratch, pretrained adaptation, generated training data, routing and model compression under fixed laptop CPU deployment budgets.

The approved scope, budgets and rewards are recorded in [BRIEF.md](BRIEF.md). The original submitted scope is preserved in [the December 3 sign-off](docs/scope_submitted_2026-12-03.md); subsequent clarifications and measured preparation evidence belong to the current brief.

## Current progress

**Notebooks 00 and 01 have completed their RealWaste CUDA runs.** Preparation exported the frozen 64 × 64 handoff; foundations completed matched tuning, three-seed comparisons, a paired warm-up ablation and checkpoint/prediction exports. The executed foundations export was reviewed before this results commit. CPU deployment measurements and the final test campaign remain pending.

**Notebook 03 has completed its RealWaste CPU study.** Three conditional VAE generators, 12 scratch-CNN fits comparing no additions, repeated real textiles and generated textiles, quality and memorization checks, and prediction exports are complete. See [the generated-data results](#completed-generated-data-study).

Notebooks 01–06 now share executable frozen-data imports, deterministic seed/loader setup and image-readiness checks. Each owner can run their notebook to validate the handoff and export a readiness report before implementing their method. See [the team quickstart](docs/team_notebook_quickstart.md).

Notebook 01 implements the pooled MLP baseline, unchanged scratch CNN, matched LR
search, three-seed comparison, paired warm-up ablation, verified artifact caching,
holdout/validation prediction exports, figures and a portable model handoff. See
[the foundations run guide](docs/foundations_run_guide.md) for setup commands and scope.

| Notebook | Responsibility | Current status |
|---|---|---|
| `00_data_preparation.ipynb` | Inventory, duplicate decisions, partitions, resolution pilots and frozen artifacts | Executed on RealWaste; 64 × 64 selected; handoff validated |
| `01_foundations.ipynb` | Tuned baseline, scratch CNN and training-recipe ablation | Executed on RealWaste: 11 ten-epoch fits, nine final run records, exports reviewed |
| `02_adaptation.ipynb` | Pretrained adaptation and random-initialization control | Shared data/seed/readiness setup implemented; adaptation methods pending |
| `03_generated_data.ipynb` | Conditional VAE and real-repeat/no-addition controls | Executed on RealWaste (CPU): 3 generators, 12 ten-epoch fits, nine final run records, quality and memorization checks |
| `04_decision_layer.ipynb` | Learned routing, rules and reward/collapse audit | Shared data/seed/readiness setup implemented; policy methods pending |
| `05_compression_cost.ipynb` | Distillation, quantization and common CPU benchmark | Shared data/seed/readiness setup implemented; method/benchmark work pending |
| `06_trust.ipynb` | Calibration, robustness, explanations, group audits and recommendation | Shared data/seed/readiness setup implemented; measured analyses pending |
| `final_project.ipynb` | Required integrated reproduction notebook | Integration scaffold |

These statuses distinguish working shared components from completed experimental sections. Completing preparation does not establish deployment suitability.

## Fixed deployment requirements

| Requirement | Approved limit |
|---|---|
| Median decoded-RGB-to-decision latency | ≤25 ms |
| 95th-percentile latency | ≤50 ms |
| Total serialized inference weights and buffers | ≤50 decimal MB, including every deployed model and router |
| Validation Textile Trash recall | ≥70%; deferred textiles count as misses |
| Reference inference conditions | Core Ultra 7 155U, 32 GB RAM, Windows 11 Pro, one CPU thread, batch 1 |

Official timing includes preprocessing and every invoked model, with disk access and human response excluded. Use 30 warm-up inputs and at least 300 timed inputs. The starter forward-pass timing helper is supplemental; it does not establish compliance with the end-to-end budget.

## Completed data preparation

### Dataset and duplicate audit

[RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste), licensed CC BY 4.0, contains **4,752 images across nine materials**: Cardboard, Food Organics, Glass, Metal, Miscellaneous Trash, Paper, Plastic, Textile Trash and Vegetation. This order is shared by labels and model outputs.

Notebook 00 decodes every image, records relative image IDs and original dimensions, hashes original-resolution EXIF-oriented RGB pixels, and measures contrast. The raw images remain unchanged.

| Audit result | Observed value |
|---|---:|
| Original images | 4,752 |
| Images in exact decoded-pixel duplicate groups | 0 |
| dHash candidate pairs at Hamming distance ≤4 | 442 |
| Visually reviewed pairs | 6 |
| Reviewed pairs judged distinct | 5 |
| Confirmed photographic duplicate pairs | 1 |
| Unreviewed candidate pairs | 436 |
| Working inventory after confirmed duplicate exclusion | 4,751 |

`Food Organics_81.jpg` and `Food Organics_82.jpg` depict the same photograph, although their decoded-pixel hashes differ. The general rule retains the lexicographically smallest image ID in each confirmed duplicate component, retaining 81 and excluding 82 before partitioning. The other five reviewed pairs contain different objects and remain available. Static comparisons and original pixel hashes are saved as evidence.

dHash is a similarity screen, not an exclusion rule. The remaining 436 pairs are **unverified**, so the audit does not establish that every photographic duplicate has been removed. Shared backgrounds cause false matches; automatically discarding all candidates would remove unsupported cases.

### Frozen partitions and audit groups

Use partition seed **2026**. Within each material, allocate floor(60%)/floor(10%)/floor(15%)/remainder to train/holdout/validation/test. After allocating all four partitions, retain 120 training textiles and mark the remaining 70 training textiles as excluded. The cap does not move images into evaluation sets.

| Partition | Images | Textile Trash | Low contrast | Purpose |
|---|---:|---:|---:|---|
| Train | 2,778 | 120 | 555 | Fit model weights and RGB normalization |
| Holdout | 473 | 31 | 94 | Fit downstream calibration, policies and thresholds |
| Validation | 710 | 47 | 142 | Resolution pilots, tuning, model selection and audits |
| Test | 720 | 50 | 144 | Final evaluation after all team choices are frozen |
| Excluded training textiles | 70 | 70 | 0 | Traceability only; never used for training |

The four active partitions contain **4,681 images**; adding 70 excluded records accounts for the 4,751-image working inventory. The proposal's test count was 721; the observed count is 720 after duplicate exclusion. This amendment preserves the split rule, textile cap and deployment budgets.

Low contrast is the standard deviation of resized grayscale pixels using coefficients 0.299/0.587/0.114. Within each active split, select the lowest floor(20% × N), breaking ties by image ID. Selection uses neither material labels nor model predictions. The final contrast resolution is **64 × 64**.

### Resolution pilot results

Both pilots used the same scratch CNN, seed 0, AdamW, learning rate 0.001, weight decay 0.01, batch 64, three epochs, one epoch of linear warm-up followed by cosine decay, and gradient clipping at 1.0. Each resolution fitted normalization on retained training images only. The best epoch was selected by validation macro F1, then lower validation loss, then earlier epoch. Holdout and test were not passed to the pilot models.

| Input size | Selected epoch | Validation macro F1 | Textile recall | GPU epoch-loop time | Total pilot time |
|---|---:|---:|---:|---:|---:|
| 64 × 64 | 3 | 0.480258 | 1/47 = 2.13% | 60.126 s | 78.680 s |
| 128 × 128 | 3 | 0.465679 | 0/47 = 0.00% | 91.493 s | 105.225 s |

**Selected resolution: 64 × 64.** The predeclared rule promotes 128 only if its macro F1 improves by at least 0.03, textile recall does not decrease, and its three-epoch GPU loop takes at most 180 seconds. Here, the macro F1 change is approximately **−0.014579**, textile recall decreases, and the time condition passes. The first two conditions fail, so 64 is retained.

Epoch-loop time includes training, validation and batch image loading. Normalization fitting, model setup and exports are outside that measure; total pilot time is reported separately. These GPU training times are not CPU inference latency measurements.

Both pilots have textile recall far below the fixed 70% deployment requirement. Their role is resolution selection. They are single-seed, three-epoch measurements, not the final three-seed comparison or a deployment recommendation. Main foundations experiments use their own declared training budget and checkpoints.

### Training normalization and frozen identity

The selected pilot supplies training-only RGB population statistics on the 0–1 pixel scale:

| Channel | Mean | Standard deviation |
|---|---:|---:|
| R | 0.598343 | 0.152222 |
| G | 0.619564 | 0.152191 |
| B | 0.632215 | 0.175981 |

Displayed statistics are rounded. Consumers must load full-precision values from `metadata.json`, rather than copy this table or refit statistics.

- Source archive SHA-256: `1ede08b32358ee62065bcc1c8cb47a2ece04e8dff5b1fb53342bb8750895b2f3`.
- Frozen manifest SHA-256: `ad533ed0c4e54cd31789b13ce265cbe0db9ca4b95600198397e30331c9cf3213`.
- Recorded pilot directory: `results/resolution_pilots/ab40c29ef66fac3a/`.
- Final development loader exposes `train`, `holdout` and `val`; test access is disabled by default.

The schema-2 metadata binds resolution, normalization, split counts, the source archive, manifest, audit coverage, source/config hashes and pilot evidence. It records partial visual-review coverage explicitly. A different existing freeze is rejected instead of silently overwritten.

## Completed foundations study

### Protocol and observed run

Notebook 01 completed study **`study_223d9b170280de72`** on December 8, 2026, using
Python 3.12.10 and PyTorch 2.9.1+cu128 with CUDA selected on the MSI training laptop.
The same frozen manifest, 64 × 64 RGB inputs, train-only normalization and class order
from preparation were loaded. Development counts were 2,778 train, 473 holdout and
710 validation images, including 120/31/47 textiles respectively.

The pooled MLP uses 16 × 16 adaptive RGB pooling, a 128-unit ReLU hidden layer and
nine logits: **99,593 parameters**. The original shared scratch CNN uses three
32/64/128 Conv-BatchNorm-ReLU-pool stages, global pooling, dropout 0.2 and nine logits:
**94,857 parameters**. Their measured serialized state sizes were 0.400733 MB and
0.388702 MB. These state-only measurements are supplemental; the deployed bundle
size and common end-to-end CPU benchmark still require measurement.

Both models passed the separate nine-training-image, 200-step correctness check,
with all examples memorized, finite gradients and updated parameters. This diagnostic
used no validation or holdout examples and is outside the comparison budget.

The classifier protocol was fixed before the trials: AdamW, batch 64, weight decay
0.01, gradient clipping 1.0, ten epochs and two candidate learning rates (0.001 and
0.0003) per architecture using seed 0. There was no augmentation, class weighting,
resampling or early stopping. Epoch selection used validation macro F1, lower loss
and then earlier epoch; learning-rate ties additionally preferred the lower LR.

| Architecture | Trial LR | Selected epoch | Validation macro F1 | Validation loss |
|---|---:|---:|---:|---:|
| Pooled MLP | 0.0010 | 10 | 0.517036 | 1.330159 |
| Pooled MLP | 0.0003 | 7 | 0.434414 | 1.503112 |
| Scratch CNN | 0.0010 | 10 | 0.563455 | 1.150313 |
| Scratch CNN | 0.0003 | 10 | 0.513595 | 1.337175 |

Both architectures selected **LR 0.001**. Their selected seed-0 trials were reused
in the final comparison. Four tuning fits, four additional main-model fits and three
ablation fits account for **11 unique fits and 110 epochs**. Nine final records cover
three conditions and seeds 0, 1 and 2.

### Validation results

Each result uses its own validation-selected checkpoint on the same 710 images.
Textile numerators below always refer to the same 47 validation textiles.

| Condition | Seed | Selected epoch | Accuracy | Macro F1 | Textile recall |
|---|---:|---:|---:|---:|---:|
| Pooled MLP | 0 | 10 | 0.536620 | 0.517036 | 8/47 = 17.02% |
| Pooled MLP | 1 | 9 | 0.545070 | 0.519550 | 6/47 = 12.77% |
| Pooled MLP | 2 | 8 | 0.546479 | 0.524451 | 7/47 = 14.89% |
| Scratch CNN | 0 | 10 | 0.592958 | 0.563455 | 7/47 = 14.89% |
| Scratch CNN | 1 | 9 | 0.580282 | 0.554542 | 7/47 = 14.89% |
| Scratch CNN | 2 | 9 | 0.594366 | 0.557717 | 4/47 = 8.51% |
| CNN without warm-up | 0 | 9 | 0.602817 | 0.572440 | 7/47 = 14.89% |
| CNN without warm-up | 1 | 10 | 0.592958 | 0.563442 | 7/47 = 14.89% |
| CNN without warm-up | 2 | 9 | 0.590141 | 0.555640 | 4/47 = 8.51% |

| Condition | Macro F1, mean ± sample SD | Textile recall, mean ± sample SD | Textile FPR, mean ± sample SD | GPU epoch-loop seconds, mean ± sample SD |
|---|---:|---:|---:|---:|
| Pooled MLP | 0.520345 ± 0.003771 | 0.148936 ± 0.021277 | 0.008547 ± 0.002304 | 196.144 ± 11.410 |
| Scratch CNN | 0.558571 ± 0.004518 | 0.127660 ± 0.036852 | 0.003017 ± 0.003017 | 200.048 ± 2.291 |
| CNN without warm-up | 0.563841 ± 0.008407 | 0.127660 ± 0.036852 | 0.003017 ± 0.001508 | 217.048 ± 14.052 |

The scratch CNN improves mean validation macro F1 over the pooled MLP by about
**0.038226**, or **3.82 percentage points**, while its average textile recall is lower.
**None of the nine runs meets the fixed 70% textile-recall requirement.** All three
conditions also have zero textile recall within the low-contrast validation slice.
The seed-0 CNN confusion matrix shows additional weaknesses for Miscellaneous Trash.
These are recorded failures for subsequent adaptation/trust work; the deployment
limits and frozen split are not changed to accommodate them.

The saved per-seed audits contain 95% Wilson intervals, supports and false-positive
denominators for all nine materials in the full, low-contrast and remaining slices.
Sample SD uses three training seeds (ddof = 1). The seeds reuse the same images;
their predictions are not pooled into a larger independent validation sample.

### Paired training-recipe ablation

The full CNN recipe warms up linearly during epoch 1, then follows cosine decay.
The ablation uses constant base LR during epoch 1 and the identical later cosine
phase. Each pair has the same initialization, per-epoch image order, selected LR,
epochs, optimizer, clipping and weight decay. All three initialization/order checks
passed; the ablation received no additional tuning.

| Seed | Macro F1 difference: no warm-up minus full | Textile-recall difference |
|---|---:|---:|
| 0 | +0.008985 | 0.000000 |
| 1 | +0.008900 | 0.000000 |
| 2 | -0.002077 | 0.000000 |
| Mean ± sample SD | +0.005269 ± 0.006362 | 0.000000 ± 0.000000 |

The condition without warm-up has the highest observed mean macro F1, but the
paired improvement is small, changes direction for seed 2 and does not improve
textile recall. Three seeds do not establish a general advantage. The full-recipe
`scratch_cnn` remains the documented common control for downstream work; the
ablation is retained as a separate condition. Any later method must identify the
exact recipe and checkpoint it uses. Longer training or a changed recipe would be a
separately declared experiment, rather than a replacement for these fixed-budget results.

### Exports and team handoff

Measured evidence lives under `results/foundations/study_223d9b170280de72/`:

- study/input identity, all four tuning trials and the validation-only selection;
- all 11 unique run records with histories, best-epoch validation predictions,
  metrics, per-material/slice audits and artifact hashes;
- nine final selected checkpoints registered by relative path and SHA-256;
- aligned holdout predictions for the nine final runs, exported only after selection;
- individual metrics, means/sample SD, paired effects, confusion counts and figures;
- `completion.json` with status `foundations_validation_complete_test_not_evaluated`;
- `handoff_bundle.json` identifying the portable ZIP and its checksum.

Checkpoints and `checkpoints/foundations/handoff_223d9b170280de72.zip` stay outside
Git. Share this ZIP alongside the frozen data handoff; teammates use
`load_foundations_checkpoint(path, expected_sha256, device = 'cpu')` and the registry.
Keep both nonselected tuning trials and all checkpoint files needed for cache checks.
The early `data_readiness.json` status describes setup before training; final method
completion is recorded separately in the study's `completion.json`.

The review checked all 22 pages of Daniel's executed PDF, all 110 displayed epoch
records, trial/epoch selection, visible seed summaries and eight figures against the
provided implementation. Values here are rounded from that export; the CSV/JSON
artifacts retain full precision. A PDF cannot independently verify local checkpoint
bytes, complete off-screen table columns or bundle contents. The read-only commands
in [the precommit review](docs/foundations_precommit_review.md) check saved file hashes.
No test model performance or CPU-budget compliance is claimed by this milestone.

## Completed generated-data study

### Protocol and observed run

Notebook 03 completed study **`study_493a7b9b36b1754c`** on December 9, 2026.

- **Environment:** CPU with 4 threads, Python 3.12.1 and PyTorch 2.9.1+cpu.
- **Inputs:** the same frozen handoff as notebook 01: manifest, 64 × 64 RGB inputs,
  train-only normalization and class order.
- **Image cache:** decoded images are cached once as 8-bit pixels. On all 3,961
  development images the cache reproduces the shared loader's tensors exactly.

**Generator.** A conditional VAE trained on the 2,778 training images only.

- **Architecture:** four stride-2 convolution stages (32/64/128/256 channels) and a 64-d
  latent. A one-hot material label is joined to the encoder features and to the latent.
  **2,208,707 parameters.**
- **Training:** Bernoulli likelihood on [0, 1] pixels and β = 1 with a 10-epoch linear KL
  warm-up. Adam at 0.001, batch 64, 40 epochs. The final epoch is kept, and validation
  ELBO is only monitored.
- **Runs:** one generator per seed, 11 to 13 minutes each on CPU.
- **Correctness check:** the generator code passed a shape check and a nine-image memorization
  check before the real fits.

Each training set is used to train the notebook 01 scratch CNN with the same recipe:

| Condition | Training images | Textiles |
|---|---:|---:|
| No additions | 2,778 | 120 |
| Real textiles repeated (each retained textile copied once) | 2,898 | 240 |
| CVAE textiles added (120 samples conditioned on Textile Trash) | 2,898 | 240 |

- **Learning rate.** Each condition ran its own two-learning-rate search (0.001 and
  0.0003) at seed 0, using notebook 01's selection rule. All three selected **0.001**.
- **Fits.** With seeds 1 and 2 this gives 12 classifier fits and nine final runs.
- **Pairing.** Within each seed, the three conditions share initial weights.
- **CPU baseline.** The no-addition fits were retrained on CPU from the same initial
  weights and epoch orders as notebook 01's GPU fits. Macro F1 differed by 0.0064 or less,
  and textile hits by at most 1.

### Validation results

| Condition | Seed | Selected epoch | Macro F1 | Textile recall | Textile FPR |
|---|---:|---:|---:|---:|---:|
| No additions | 0 | 9 | 0.568466 | 8/47 = 17.02% | 2/663 = 0.30% |
| No additions | 1 | 10 | 0.549875 | 6/47 = 12.77% | 3/663 = 0.45% |
| No additions | 2 | 10 | 0.564124 | 4/47 = 8.51% | 0/663 = 0.00% |
| Real textiles repeated | 0 | 8 | 0.584760 | 16/47 = 34.04% | 12/663 = 1.81% |
| Real textiles repeated | 1 | 10 | 0.575340 | 18/47 = 38.30% | 15/663 = 2.26% |
| Real textiles repeated | 2 | 10 | 0.593009 | 18/47 = 38.30% | 15/663 = 2.26% |
| CVAE textiles added | 0 | 10 | 0.564421 | 10/47 = 21.28% | 5/663 = 0.75% |
| CVAE textiles added | 1 | 10 | 0.558203 | 9/47 = 19.15% | 9/663 = 1.36% |
| CVAE textiles added | 2 | 10 | 0.582557 | 11/47 = 23.40% | 4/663 = 0.60% |

| Condition | Macro F1, mean ± sample SD | Textile recall, mean ± sample SD | Textile FPR, mean ± sample SD | CPU epoch-loop seconds, mean ± sample SD |
|---|---:|---:|---:|---:|
| No additions | 0.560822 ± 0.009725 | 0.127660 ± 0.042553 | 0.002514 ± 0.002304 | 193.482 ± 28.292 |
| Real textiles repeated | 0.584370 ± 0.008841 | 0.368794 ± 0.024568 | 0.021116 ± 0.002612 | 198.684 ± 37.449 |
| CVAE textiles added | 0.568394 ± 0.012654 | 0.212766 ± 0.021277 | 0.009050 ± 0.003991 | 187.319 ± 10.854 |

| Paired comparison | Macro F1 difference, mean ± sample SD | Textile hits per seed (0, 1, 2) |
|---|---:|---:|
| Real repeat minus no additions | +0.023548 ± 0.006511 | +8, +12, +14 |
| CVAE minus no additions | +0.007572 ± 0.011258 | +2, +3, +7 |
| CVAE minus real repeat | -0.015976 ± 0.005045 | -6, -9, -7 |

- **Repeating real textiles helped most.** It improved macro F1 and textile recall in
  every seed, at the cost of more false textile alarms.
- **Generated textiles helped less.** They raised textile recall, but the macro F1 change
  is not consistent across seeds. They were below the real repeat in every seed.
- **No run met the 70% textile-recall requirement.**
- **No run found any low-contrast textile.** All nine found 0 of the 5 low-contrast
  validation textiles.

**Quality and memorization.**

- **Not recognisable as textiles.** The samples are blurry. The same-seed no-addition CNN
  labelled none of the 360 generated textiles as textile. In its 128-d features:
  - Fréchet distance to validation textiles was 38 to 55, against 2.6 to 2.9 for real
    training textiles.
  - k = 3 recall against training textiles was 0.00 to 0.06.
- **No copying.** 3 of 360 samples fell below the near-copy threshold: the closest any
  validation textile comes to a training image. Their nearest training images were Glass
  and Plastic photos, not textiles.
- **No memorization in reconstruction.** Validation-textile reconstruction error was only
  about 30% above training-textile error.

For this component, repeating real textiles is recommended over CVAE samples, as risk 2 of
the brief anticipated. Even so, it is not a fix for the textile requirement. The
notebook's Section 7 gives the full interpretation and limitations.

## Completed Compression Cost

| Model | Accuracy | Textile Recall | Size (MB) | Median Latency (ms) |
|---|---:|---:|---:|---:|
| Teacher | 81.69% | 72.34% | 44.81 | 6.10 |
| Labels-only student | 58.87% | 12.77% | 0.39 | 2.67 |
| Distilled student | 56.34% | 0.00% | 0.39 | 2.65 |
| Dynamic INT8 (Quantization) | 81.69% | 72.34% | 44.71 | 5.97 |
| Static INT8 per-tensor (Quantization) | 80.28% | 68.09% | 11.23 | 2.00 |
| Static INT8 per-channel (Quantization) | 80.89% | 71.63% | 11.32 | 2.08 |

Distillation was unsuccessful, reducing accuracy and resulting in 0% Textile Trash recall. Dynamic quantization maintained accuracy but provided minimal computational savings. Static per-channel quantization produced the best overall results, reducing model size by approximately 75% and inference time by 66%, with less than a one percentage point drop in accuracy which is why it is recommended.

### Exports and team handoff

Measured evidence lives under `results/generated_data/study_493a7b9b36b1754c/`:

- the study record: protocol, data identity, source hashes and environment;
- cache, split-overlap, addition, generator shape and generator memorization checks;
- three generator records, with histories and the hashes of each seed's 120 sampled
  textiles;
- all 12 classifier run records, with histories, validation predictions, metrics and
  per-material/slice audits;
- tables for:
  - tuning, selected learning rates and per-seed metrics;
  - means and sample SD, paired differences and slice audits;
  - sample quality, nearest neighbours, the conditioning check and CPU reproduction;
- aligned holdout predictions for the nine final runs, exported only after selection, in
  the same columns as notebook 01;
- `checkpoint_registry.csv`, giving relative checkpoint paths and SHA-256 for the nine
  final runs;
- nine figures, plus `results/generated_data/component_handoff.json`.

**Checkpoints.** They stay outside Git in `checkpoints/generated_data/`. They are shared as
`handoff_493a7b9b36b1754c.zip`: 18 files, 31.8 MB, SHA-256
`94aa0ab233163e2a9a75e6507c1e0ea4ef938e8fa7cf46a24cc4d351be515e5f`. To use them:

1. Unzip the archive in the project root.
2. Check each `best.pt` against the registry's SHA-256.
3. Load it into `build_foundations_model('scratch_cnn')` from its stored `state_dict`.

The final team freeze and test campaign remain separate from this notebook.

## Setup and execution

### Environment

The reviewed real-data run used **Python 3.12.10**, **PyTorch 2.9.1+cu128** and an **NVIDIA GeForce RTX 3060 Laptop GPU**. Training hardware is the MSI i7-12700H laptop with 16 GB RAM. Official inference measurements will use the separate CPU reference machine listed above.

From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Select this `.venv` as the notebook kernel. The requirements file remains a development dependency list, not a complete version lock. Record the verified environment before final submission and rehearse installation on the CPU reference machine; document GPU/CPU wheel differences.

### Data and handoff locations

Keep the downloaded archive at `data/raw/realwaste.zip` and extract the dataset so the nine material folders are under `data/raw/realwaste-main/RealWaste/`.

| Location | Contents and use |
|---|---|
| `data/raw/` | Original archive and images; local and ignored by Git |
| `data/processed/provisional/` | Intermediate snapshot; ignored and unsuitable for experiment loading |
| `data/processed/realwaste/` | Frozen `manifest.csv` and `metadata.json`; local shared handoff, ignored by Git |
| `results/data_audit/` | Current audit CSV/JSON tables, exclusions, review evidence and figure; commit these |
| `results/resolution_pilots/` | Pilot metrics, histories, decision and provenance CSV/JSON; commit these |
| `*.pt` pilot checkpoints | Retain locally or transfer outside Git; hashes remain in run records |
| `results/foundations/` | Readiness, study/run records, CSV/JSON tables and figures; commit current evidence |
| `checkpoints/foundations/` | Best checkpoints and the portable handoff ZIP; ignored and shared outside Git |

Distribute the same frozen manifest and metadata to teammates outside Git and verify the manifest hash above. Each machine also needs the same raw dataset. Committing the repository alone does not distribute ignored data or checkpoints. Retain local pilot checkpoints because cache verification requires their contents and hashes.

### Run order

1. On a new preparation machine, run [notebook 00](notebooks/00_data_preparation.ipynb) top to bottom with CUDA available. It records the archive checksum, creates audit evidence, runs or verifies cached pilots, exports the handoff and adds observed evidence to the brief. The reviewed run is already complete.
2. Receive the existing frozen handoff and raw dataset. The common `src/experiment_data.py` setup pins the reviewed manifest, full-precision normalization and recorded archive identity, and creates deterministic datasets/loaders. For an input-only check in notebook 01, run through Section 4.1. Notebook 01's complete Run All also performs training and exports; the other owner notebooks retain their documented method status. See [the team quickstart](docs/team_notebook_quickstart.md).
3. Run the complete [notebook 01](notebooks/01_foundations.ipynb) on the frozen handoff. It uses the now-frozen foundations protocol: two LR trials per architecture, ten epochs, batch 64 and seeds 0/1/2. The selected two seed-0 trials are reused, so tuning plus comparison/ablation requires 11 unique fits. The real-data run and export review are complete for the study above. On the original environment, intact matching runs are verified and reused. Missing or changed artifacts stop for inspection.
4. Component owners implement notebooks 02–06 and return compatible checkpoints, configurations, histories and aligned holdout/validation predictions. See [the notebook contract](docs/notebook_contract.md) and [the Section 1 plan](docs/section1_plan.md).
5. Integrate completed components in [the master notebook](notebooks/final_project.ipynb). Freeze all team choices before the single final test campaign. The master must not silently retrain missing checkpoints or repeatedly score test during development.

See [the preparation guide](docs/preparation_handoff.md) for implementation rationale and reproduction details.

## Validation

Run the complete unittest suite and the instructor's utility checks:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python tests/test_utils.py
```

Local constructed-data verification passes **54 unit tests and four utility checks**. The 14 preparation/pilot tests cover duplicate components and contradictory reviews, count derivation, train-only normalization, both image/model resolutions, freeze loading, invalid metadata, input changes, pilot caching/corruption, the resolution rule and brief-update idempotence. CPU smoke tests explicitly select CPU even when CUDA is available; a regression test simulates that hardware condition.

Eight shared-starter integration checks cover a different valid freeze, altered normalization, missing inputs, changed sampled raw pixels, seed resets, repeatable train ordering, stable evaluation order and all six notebooks. Their shared code cells were executed in notebook order against the same isolated constructed image fixture on CPU, substituting only the fixture's identity pins and CPU availability. Their manifest, normalization and sampled tensor fingerprints agreed. Tests select cells tagged `shared_setup`, so later owner training cells are outside smoke-test execution. The original starter templates had empty outputs and retain the actual RealWaste identity pins. Notebook 01 now has a completed real-data export; other owners run their own readiness checks locally.

Fifteen foundations tests exercise real CPU training on constructed images, all
four tuning trials and nine final run records, checkpoint/prediction reload, exact
seed-0 reuse, validation-only selection, paired initialization/order, the fixed
warm-up ablation, input changes and missing/altered/incomplete caches. The complete
55-cell foundations notebook is executed twice in order on a constructed CPU
fixture; its second pass cannot refit comparison models. Shortened epochs and
diagnostics are explicitly labeled test overrides, not delivered official settings.
All 40 delivered code cells parse and contain at most one display/show. The completed
real CUDA export was reviewed separately: all expected fits and final runs are visible,
and the final interpretation agrees with the observed metrics. Some wide PDF tables
and code lines are clipped; the executed IPYNB and saved CSV/JSON remain the evidence
for complete columns and exact values. This review did not independently access the
Windows checkpoint or raw-image files.

All 18 code cells in the reviewed notebook-00 export parse successfully. The export contains no traceback or warning output and reaches the validated frozen handoff and brief update. Observed split totals, audit coverage and promotion-rule flags agree with the displayed outputs. This review used the exported notebook; it did not independently rehash the files on Daniel's laptop.

Earlier synthetic execution also exercised the preparation notebook twice with explicit CPU-only overrides to check figures, exports and cached reruns. Constructed-input checks, the resolution pilots and the completed foundations comparison serve different purposes; the common CPU benchmark and final team test campaign remain subsequent milestones.

## Shared implementation and coding conventions

| Module | Responsibility |
|---|---|
| `src/config.py` | Labels, seeds, textile cap, budgets and router reward |
| `src/data.py` | Image inventory, partitions, dHash candidates and contrast groups |
| `src/preparation.py` | Confirmed duplicates, partition checks, provenance, exports and brief evidence |
| `src/prepared_data.py` | Frozen-data loader with test hidden by default |
| `src/experiment_data.py` | Pinned team handoff, deterministic run setup/loaders and sampled image-readiness checks |
| `src/image_data.py` | Image decoding, training-only normalization and PyTorch Dataset |
| `src/models.py` | Original shared scratch CNN, reused unchanged by preparation/foundations |
| `src/foundations_models.py` | Pooled MLP baseline and foundations model factory |
| `src/training.py` | Reusable classifier fitting, paired schedule and aligned inference |
| `src/artifacts.py` | Portable records, valid tables, tensor checksums and cache validation |
| `src/foundations.py` | Frozen foundations protocol, study identity, diagnostics and cached trials |
| `src/foundations_reporting.py` | Seed/group metrics, pairing checks, registry and portable bundle |
| `src/foundations_plots.py` | Separate figures generated from saved result evidence |
| `src/resolution_pilots.py` | Matched pilots, verified caching and fixed promotion rule |
| `src/evaluation.py` | Slice/material metrics, Wilson intervals, FPR and deferral-aware recall |
| `src/utils.py` | Instructor helpers with consistent formatting, comments and docstrings |

The instructor's utility behavior and tests are retained. Project partitioning lives in `src/data.py` because class-proportional allocation and a training-only cap require different behavior from the starter split helper. Undefined metric denominators are reported as null.

Shared Python style uses single quotes, spaces around assignments/defaults/keyword arguments, readable multiline expressions and comments around meaningful operations. Notebook subsections group related work; they are not required for every cell. The selected image size comes from frozen metadata; the legacy `IMAGE_SIZE` placeholder is not the experiment source of truth.

## Team contributions

| Component | Owner |
|---|---|
| Data, baseline and training foundations | Daniel Castillo |
| Adaptation | Abhi Patel |
| Generated data | Bryan Jacome |
| Decision layer | Nouroz Ali |
| Compression and cost | Eric Ly |
| Trust, recommendation and master integration | Daniel Castillo, with component-owner audit support |

## Remaining milestones

- Share the registered foundations and generated-data checkpoint bundles and coordinate downstream controls and prediction interfaces.
- Complete each owner's method, controls and compatible exports.
- Complete CPU end-to-end benchmarks, calibration, robustness, explanations, both-group audits and mitigation.
- Freeze final candidates; run and log the final test campaign; make the ship/do-not-ship decision against unchanged budgets.
- Finish the model card, integrated master, report, slides, environment lock and clean-clone reproduction rehearsal.
- Record the required 20–25 minute presentation and add the presenter, actual duration and tested Humber OneDrive view link.

The full README is updated at completed milestones and before commits to keep implementation status, measured results, run instructions and remaining work aligned.

## References and assistance

- Single, S., Iranmanesh, S., & Raad, R. (2023). *RealWaste*. UCI Machine Learning Repository. https://doi.org/10.24432/C5SS4G.
- Instructor's Blackboard final-project instructions, starter notebook, utility helpers and tests.
- Instructor approval and clarifications dated December 4, 2026, preserved in the current brief.
- Torchvision ResNet-18 with `IMAGENET1K_V1` weights is the approved planned adaptation checkpoint. Preparation pilots use random initialization and no pretrained features.
- Module 07 lesson code (conditional VAE, Fréchet distance, k-NN precision/recall and nearest-training distance) was adapted for notebook 03.
- Kingma, D. P., & Welling, M. (2014). Auto-encoding variational Bayes. *ICLR*.
- Sohn, K., Lee, H., & Yan, X. (2015). Learning structured output representation using deep conditional generative models. *NeurIPS*.
- Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., & Hochreiter, S. (2017). GANs trained by a two time-scale update rule converge to a local Nash equilibrium. *NeurIPS*.
- Kynkäänniemi, T., Karras, T., Laine, S., Lehtinen, J., & Aila, T. (2019). Improved precision and recall metric for assessing generative models. *NeurIPS*.
- OpenAI ChatGPT assisted with planning, preparation code, test cases, shared-data interfaces, notebook templates, source formatting and documentation. Daniel reviewed and executed notebooks 00 and 01; each team member remains responsible for reviewing, executing and defending their owned implementation and results.
- Anthropic Claude assisted with the generated-data implementation, checks and documentation for notebook 03. Bryan reviewed and executed notebook 03 and is responsible for its results.
