# Section 1: data, baseline and training foundations

> **Historical run record.** This document describes the component at the time of development. For the submitted results, environment and run order, use the [current guide](../README.md).

Status: notebook 00 completed its RealWaste CUDA run, including evidenced duplicate handling, proportional splits, both resolution pilots, train-only normalization and validated exports. The selected resolution is 64 × 64. Observed train/holdout/validation/test counts are 2,778/473/710/720, plus 70 excluded training textiles. The README records measured pilot results and the frozen manifest hash. Notebook 01 has also completed its real-data CUDA tuning, three-seed comparisons, paired warm-up ablation and exports. No test predictions have been produced.

Notebook 01 now implements the full baseline/CNN/ablation study, with a frozen
protocol, real training, verified cache/checkpoint handling and complete exports.
Constructed-data checks include full notebook execution and a cached rerun. Actual
RealWaste foundations measurements are recorded in the README and reviewed under
`docs/foundations_precommit_review.md`; study `223d9b170280de72` completed all
11 ten-epoch fits. Mean validation macro F1 is 0.520345 for the MLP, 0.558571
for the CNN and 0.563841 for the no-warm-up condition. None meets the 70% textile
recall requirement. See `docs/foundations_run_guide.md` for reuse and transfer.

## Responsibility and dependencies

Daniel owns Sections 1 and 6 and master-notebook integration, with teammate audit support. Abhi owns adaptation, Bryan generation, Nouroz routing and Eric compression/cost. Every owner must return per-seed outputs, checkpoints and run metadata. Daniel's first delivery unblocks everyone: fixed class mapping, audited manifest, chosen image size and evaluation functions. Freeze shared interfaces before simultaneous training work.

Use the MSI i7-12700H / RTX 3060 Laptop 6 GB / 16 GB RAM for training. Use the approved Core Ultra 7 155U / 32 GB / Windows 11 Pro laptop for ALL official CPU costs. Training on the GPU does not change the CPU deployment budget. Move checkpoints and the manifest between machines outside Git, and verify SHA-256 hashes. Do not time via a OneDrive-synced checkpoint path. Use the same Python/package versions, while documenting any CPU/GPU torch wheel difference.

## Notebook organization

Keep the supplied `notebooks/final_project.ipynb` as the final master notebook. Development notebooks are organized by responsibility; Section 1 has two chunks because data preparation is shared and training is rerun separately:

1. `00_data_preparation.ipynb`: obtain/inventory data, inspect training examples, verify hashes and duplicates, create the four splits, run resolution pilots, freeze resolution and final contrast groups, export manifest and audits.
2. `01_foundations.ipynb`: load the frozen artifacts, show protocol, sanity-check shapes/metrics, tune baseline and scratch CNN, run three seeds and warm-up ablation, export validation results and learning curves. No test model evaluation.
3. Other owners can use `02_adaptation`, `03_generated_data`, `04_decision_layer`, `05_compression_cost` and `06_trust` development notebooks calling shared modules. Do not build their implementations in Daniel's branch.

The master calls the same functions; it must not independently re-split, re-tokenize, redefine models or silently retrain missing checkpoints. Final test evaluation belongs to a separately authorized freeze stage. Document how a clean clone obtains verified checkpoints or reproduces them, without silently scoring test during exploratory Run All.

## Milestones and commit boundaries

| Order | Work | Evidence required before next step |
|---|---|---|
| 1 | Approval corrections, fixed config, setup | BRIEF diff, hardware roles, Blackboard date, ownership |
| 2 | Data inventory and leakage audit | Dataset URL/license/archive hash, stable IDs, decoded-pixel hashes, duplicate review, counts, excluded IDs |
| 3 | Paired resolution pilots | Both validation records and training times; selected size and reasons in BRIEF; no test metrics |
| 4 | Freeze protocol and interfaces | Manifest/config hashes; contrasts and group counts; train-only normalization; class mapping; learning-rate search and ablation plan |
| 5 | Tune baseline and main CNN | Two LR trials each using seed 0 and equal epochs; both trial results including losses and slice audits |
| 6 | Final validation comparison | Three seeds per baseline/main/ablation, best checkpoints, histories, individual metrics, means/sample SD, confidence intervals |
| 7 | Handoff and documentation | Shared artifact loading tested, checkpoint registry, README run order, foundations report evidence |

Suggested schedule: December 7 approval/setup/data; December 8 pilots and artifact handoff; December 9 foundations tuning/runs; December 10 integration and audits; December 11 comparison freeze; December 12 final test and clean-clone rehearsal/report/video; December 13 buffer and submission. Coordinate other owners in parallel after data/protocol freeze. The final test campaign starts only when ALL team choices are frozen, not when Section 1 finishes.

## Frozen foundations classifier protocol (December 8, before trials)

- Inputs: the chosen RGB resolution; shared split IDs. Pixel mean/SD estimated on training only; ImageNet pretrained normalization, if used for adaptation, is explicitly documented as checkpoint preprocessing.
- Baseline: adaptive average pooling to 16 × 16, flatten, a 128-unit ReLU MLP and nine logits. This preserves a tuned, learnable simple baseline trained with the same optimizer family.
- Scratch CNN: three Conv–BatchNorm–ReLU–MaxPool stages (32/64/128 channels), global average pooling, dropout 0.2 and nine logits. Random weights; no pretrained features. Report actual parameter counts rather than guessing them.
- Optimizer: AdamW; candidate learning rates 0.001 and 0.0003; weight decay 0.01; batch 64; 10 epochs; gradient clipping at 1.0. These settings are frozen for foundations before trials and available in `src.foundations.default_protocol`. Every owner uses matched classifier budget/tuning effort; method-specific generator/router objectives remain distinct and documented.
- Recipe: one epoch of linear warm-up followed by cosine decay; cross-entropy; shuffle seeded per run; preserve deterministic settings and generator state. If small-data BatchNorm causes instability, address it in pilots, not after comparison results.
- Selection: validation macro F1, tie broken by lower validation loss then earlier epoch. Tuning seed 0; run selected configs with seeds 0, 1, 2. If seed-0 tuning trial exactly matches the frozen config, reuse its checkpoint rather than retraining. Record reuse explicitly.
- Ablation: replace only the epoch-1 warm-up ramp with constant base LR; retain the exact same cosine phase from epoch 2 onward. Keep initial weights, data order, epochs, selected LR and every other setting matched by seed. Three seeds; no ablation retuning. Initial-state and per-epoch order hashes must match each CNN pair. Across LR trials use validation macro F1, lower loss, earlier selected epoch, then lower LR for a final tie.
- Never use holdout to train classifier weights, fit normalization on holdout/val/test, or use test to choose LR, epochs, resolution or mitigation.

## Output contract shared with teammates

Each run has an immutable ID containing method, seed and config hash. Save:

- config JSON, code commit and dirty-tree status, dataset/manifest hash, class order, resolution, environment versions, training hardware and elapsed seconds;
- epoch history (train/validation loss, accuracy, macro F1, textile recall), selected epoch and selection rule;
- best checkpoint with architecture/config, normalization, label mapping and checkpoint SHA-256; never silently overwrite evidence or retrain missing checkpoints;
- holdout/validation predictions as CSV: image_id, split, model_id, seed, y_true, y_pred, logits_0…8, probability_0…8, is_rare, low_contrast; always join by ID and validate exactly one row per image;
- per-class slice audit rows from `src/evaluation.py`, including recall intervals and FPR. At least every seed is visible; means/SD supplement individual rows;
- result tables in CSV AND JSON via `save_table`; final report plots saved from those tables.

The textile FPR is NOT calculated only on textile images (that would have no negatives). The low-contrast group is not a classification target: audit material recall/FPR within that group. Report absent denominators as null. Wilson intervals describe sampling uncertainty for one seed on the fixed validation set; seed SD describes training variation. Neither establishes industrial generalization.

## Source-helper differences

`src/utils.py` preserves the instructor's executable helper logic, with formatting, comments and docstrings updated to the team's conventions. Its split helper takes equal per-class sizes and its cap shifts allocation offsets. `src/data.py` instead allocates each class 60/10/15/remainder first, then excludes surplus textile TRAIN rows so evaluation IDs do not move. It fails on decoded-pixel duplicates until the audit resolves them; any resulting count change requires documented scope correction. dHash pairs are candidates requiring review, not automatically discarded images.

The starter `time_model` times forward passes only; retain this for optional supplemental timing, and implement ONE shared official decoded-image-to-decision benchmark with Eric. Include preprocessing and both models if invoked; exclude file I/O and human response. Report 30 warm-ups, ≥300 timed batch-1 inputs, one thread, median/p95, parameters, serialized total size and fresh-process peak RSS growth including weights. Use the same definition for every candidate.

## Acceptance checks

- Confirmed duplicate components are reduced to one representative before splitting. Exact pixel groups are checked exhaustively; visual review covers the six recorded pairs. Other dHash candidates remain unverified and this coverage limitation is exported. Do not alter labels/splits after model results.
- Proposed counts were 2,778/473/710/721 plus 70 excluded. Removing only the confirmed Food Organics copy produces 2,778/473/710/720 plus 70 excluded; derive and validate actual counts per material and record the amendment in BRIEF before comparisons. Textile counts remain 120/31/47/50.
- Low-contrast validation count is 142 if the planned counts survive audit; document tie-breaking and per-split threshold values.
- Check example batches and nine-logit output, finite loss/gradients, optimizer updates and a tiny-training-batch overfit check. A toy check must not touch held-out data.
- Tests cover split disjointness/identity/counts, exclusions, duplicate rejection, group masks, known confusion counts, Wilson bounds and deferral behavior.
- Final submission: requirements.txt from pip freeze, CPU fresh-environment rehearsal, all tables/figures generated, references include starter/AI assistance, meaningful commits across required days. Do not manufacture or backdate commits. Current main contains commits on November 29 and December 6; branch histories also need inspection before concluding the eight-day requirement is met.
