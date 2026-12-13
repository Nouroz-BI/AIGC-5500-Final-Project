# Notebook 01: full foundations implementation

> **Historical run record.** This document describes the component at the time of development. For the submitted results, environment and run order, use the [current guide](../README.md).

This update is based on merged team-starter commit
`176ec999f631fd2f84de206288d7815d008abb63`. It implements the complete foundations
comparison while reusing notebook 00's data and original CNN. Real-data results are
generated on Daniel's machine. The original delivered template had empty outputs;
the real-data run has now completed, and its 22-page PDF was reviewed.

## Completed run

Study `study_223d9b170280de72` completed all 11 ten-epoch CUDA fits with nine final
run records. Both architectures selected LR 0.001. Mean validation macro F1 was
0.520345 (MLP), 0.558571 (CNN) and 0.563841 (CNN without warm-up). No condition
met 70% textile recall. The paired no-warm-up-minus-full macro F1 change was
+0.005269 ± 0.006362 (sample SD); textile recall was unchanged within each pair.

The original full-recipe CNN remains the common downstream control, with its
ablation identified separately. The shared resolution, input preparation and budget
remain fixed. See `README.md` and `docs/foundations_precommit_review.md` for measured
evidence, review limits, the notebook's opening-status edit and commit guidance.

The following setup commands describe a fresh installation. Existing completed
work does not need another branch or full training run. Preserve the executed
notebook and local checkpoint folders when applying documentation updates.

## Setup commands

From a clean project checkout in PowerShell, update main and create a training branch:

```powershell
git switch main
git pull --ff-only
git switch -c feature/foundations-training
```

If that branch already exists, use `git switch feature/foundations-training` and
`git merge --ff-only main` instead of creating it again. Keep any existing local work
committed before switching branches.

Download Notebook01_Complete.zip into Downloads, then extract it from the repo root:

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\Notebook01_Complete.zip" -DestinationPath . -Force
.\.venv\Scripts\Activate.ps1
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
python -m unittest discover -s tests -p "test_*.py" -v
python tests/test_utils.py
```

The existing notebook-00 environment supplies the required packages. No additional
dependency is introduced. Use the MSI CUDA environment for the real comparison;
the notebook also supports explicit CPU execution through its device selection.
Tests use constructed images on CPU, regardless of GPU availability. Expected checks:
54 unit tests and four original utility checks.

Open `notebooks/01_foundations.ipynb`, select the existing project .venv kernel,
restart that kernel and Run All. Every table and figure has its own display cell.
Training progress is printed within the corresponding execution cell.

## Required existing files

- The original nine material directories, by default at
  `data/raw/realwaste-main/RealWaste/`.
- `data/processed/realwaste/manifest.csv` and `metadata.json` from completed notebook 00.
- Shared setup and source modules from merged main.

Adjust only IMAGE_ROOT if your extracted images live elsewhere. The setup pins the
reviewed manifest and full-precision normalization. All data preparation is reused;
no new resolution pilots, partitions or normalization fitting are needed.

## What Run All does

1. Load the existing 64px data handoff, mapping, group flags and train-only statistics.
2. Check development file paths and representative original pixels/tensors.
3. Record actual development file-byte hashes, code/config identity and hardware.
4. Measure model parameters and serialized state size.
5. Run train-only, nine-image overfit diagnostics for both architectures.
6. Tune the pooled MLP and scratch CNN with two learning rates each, using seed 0.
7. Reuse the selected two seed-0 trials and fit seeds 1/2 for both main models.
8. Run the matched CNN warm-up ablation for seeds 0, 1 and 2.
9. Verify paired initialization and image ordering; export all validation evidence.
10. Export selected-run holdout predictions, figures and a portable checkpoint bundle.
11. Generate an interpretation from measured results without claiming CPU-budget compliance.

There are **11 unique comparison fits of 10 epochs each**. The nine-image correctness
diagnostics are separate temporary fits, use train only, and are not comparison results.
CPU/GPU training duration is recorded; no runtime estimate is asserted before the run.

## Frozen protocol

The baseline pools RGB to 16 x 16, then uses a 128-unit ReLU hidden layer and nine
logits. The unchanged scratch CNN has 32/64/128 Conv-BN-ReLU-pool stages, global
pooling, dropout 0.2 and nine logits. Both use random initialization.

All classifier trials use AdamW, weight decay 0.01, batch 64, ten epochs and gradient
clipping at 1.0. Candidate LRs are 0.001 and 0.0003. Each architecture receives the
same two-trial tuning effort, using seed 0. Comparisons use seeds 0, 1 and 2. There is
no augmentation, class weighting, oversampling or early stopping.

Select epochs by validation macro F1, lower validation loss, then earlier epoch.
Across LR trials use the same ordering, then the lower LR if every earlier criterion
ties. Holdout plays no part in selection.

The full recipe ramps LR during epoch 1 and then uses cosine decay. The ablation
replaces the first-epoch ramp with constant base LR and leaves the later cosine
phase identical. It uses the chosen CNN LR without retuning. Parameter initialization
and every epoch's image order are hashed and must match the full recipe by seed.

The temporary correctness check uses one train image per material, 200 AdamW steps
at 0.003 with zero weight decay, and fresh diagnostic models. Both must reach
accuracy 1.0 and loss <=0.15 with finite gradients and updated parameters. A failure
stops before full trials; inspect the saved diagnostic curve before continuing.

## Files and ownership

| Location | Purpose |
|---|---|
| `src/foundations_models.py` | Pooled MLP and factory reusing the unchanged ScratchCNN |
| `src/training.py` | Reusable classifier training, schedule and aligned inference |
| `src/artifacts.py` | Valid JSON/CSV, checksums, state sizes and cache validation |
| `src/foundations.py` | Frozen protocol, input identity, diagnostics, tuning and cached runs |
| `src/foundations_reporting.py` | Per-seed/group evidence, paired effects and checkpoint bundle |
| `src/foundations_plots.py` | Individual figures from saved tables/histories |
| `results/foundations/study_<signature>/` | One identified study's source/config, runs and outputs |
| `checkpoints/foundations/<run_id>/best.pt` | Selected-epoch state/config/data identity; ignored by Git |
| `checkpoints/foundations/handoff_<signature>.zip` | Portable selected checkpoint/evidence bundle; ignored |

Each completed run has full history, best-epoch validation predictions, slice audits,
metrics, checkpoint and a checksummed completion record. Partial runs are not resumed
or silently overwritten. The final nine selected runs also receive holdout exports.
Nonselected tuning trials do not receive holdout evaluation.

Final tables include tuning trials, selected configurations, individual seed metrics,
means/sample SD, all per-class contrast-slice audits, paired ablation differences,
confusion counts and a checkpoint registry. Each table is saved as CSV and JSON.
Undefined denominators are JSON null and blank in CSV.

## Reruns and transfers

Complete matching runs are reused only after verifying metadata, histories,
predictions and checkpoint bytes. A pure Git commit with unchanged source does not
cause retraining. Different model code, protocol or captured hardware/software has a
different study identity; earlier study folders remain available.

An input-byte identity is established for the frozen manifest. Later changed raw
bytes are rejected; per-run size/mtime checks detect input changes during execution.
These identity guards complement the existing sampled pixel check; they do not make
the original visual duplicate review exhaustive.

If an incomplete run or changed/missing checkpoint is reported, inspect that named
run and restore its original files. To deliberately redo a failed attempt, first move
its incomplete run folder and matching checkpoint folder outside their active paths.
Preserve the failure evidence and rerun only after resolving its cause. Do not delete
the complete study or regenerate notebook-00 preparation to get past a cache error.

Share the generated ZIP outside Git. Extract its relative paths into the receiving
repo and use the checkpoint registry and SHA-256 values. The frozen manifest/metadata
and raw images are still shared separately. Teammates load a registered model with:

```python
from src.foundations import load_foundations_checkpoint

model, checkpoint = load_foundations_checkpoint(
    checkpoint_path, expected_sha256, device = 'cpu',
)
```

The returned checkpoint includes its configuration, class mapping, image size and
frozen normalization. It expects shared preprocessed input tensors. This loader
performs no fitting or implicit checkpoint download.

## Validation and limitations

The tests exercise real CPU optimization on constructed images, full tuning and
three-seed comparison orchestration, selected seed-0 reuse, checkpoint reload,
prediction alignment, raw-input changes, corruption/missing/incomplete caches,
validation-only selection, paired image ordering and portable exports. The complete
notebook is executed twice in notebook order on a constructed CPU fixture; the second
pass rejects any attempted comparison refit. Only this fixture uses explicitly labeled
shortened training and diagnostic overrides. Delivered settings remain official.

Notebook schemas, code parsing, <=100-character code lines and at most one
display/show per cell were checked on the delivered source. The test host executes
cells directly with fresh namespaces. Separately, the actual CUDA run completed and
its PDF results/interpretation were reviewed; file checksums require the saved artifacts
on the training machine.

Wilson intervals are per seed on the fixed validation images; sample SD describes
training variation. Repeated predictions are not pooled as independent observations.
Serialized state MB and training-loop seconds are supplemental quantities; Eric's
common end-to-end CPU benchmark and the combined deployed-model size are still needed.
No test prediction is generated here. Trust, mitigation and the final team test freeze
remain subsequent work.
