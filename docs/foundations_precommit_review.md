# Notebook 01 precommit review

> **Historical run record.** This document describes the component at the time of development. For the submitted results, environment and run order, use the [current guide](../README.md).

Reviewed milestone: December 8, 2026. Input: Daniel's executed 22-page
`01_foundations.pdf`, compared with the supplied foundations implementation and
frozen preparation contract. All unit tests had passed on Daniel's machine.

## Review outcome

The displayed implementation, outputs and final interpretation are consistent.
The run reaches the portable handoff and the final interpretation without a displayed
traceback or warning. No training-code or experimental-protocol correction is needed
for the reviewed evidence. The opening status and documentation require the completed
state recorded in this update.

| Check | Evidence and outcome |
|---|---|
| Environment | Python 3.12.10, PyTorch 2.9.1+cu128, CUDA selected (page 3) |
| Frozen input | Expected manifest, 64px, counts 2778/473/710, textiles 120/31/47 and unchanged normalization (pages 3-5) |
| Readiness | 27 sampled raw/tensor checks pass; input status is an early setup snapshot (pages 6-7) |
| Tiny-batch checks | Both models memorize 9 train examples; loss below 0.15 and parameters updated (page 8) |
| Tuning | 4 trials, 10 epochs each, equal LR search, LR 0.001 wins for both (pages 9-10) |
| Main comparison | 9 final records, all seeds 0/1/2, selected seed-0 reuse (pages 11-13) |
| Total training | 110 displayed epoch records across exactly 11 unique fits, epochs 1-10 for each |
| Epoch choice | Displayed selected epochs agree with the validation histories |
| Summary arithmetic | Recomputed means/sample SD agree within rounding error of the printed seed values (pages 13-14) |
| Ablation pairing | All three initial-state and image-order checks are true; effects have correct sign (page 16) |
| Group audit | Full/low/other textile recall and FPR shown; all materials exported; low-contrast textile recall is zero (page 15) |
| Figures | 8 figures: diagnostic, training loss, validation loss, validation macro F1, seed F1, textile intervals, CNN confusion and paired ablation |
| Handoff | 9 registered checkpoints and a generated ZIP are displayed (pages 16 and 21) |
| Interpretation | Correct observed winner, small mixed-sign ablation effect, failed textile recall and outstanding CPU/test work (page 22) |

The PDF clips some wide code lines, hash strings and table columns. Complete source
and saved CSV/JSON are required for exact hashes, all interval endpoints and complete
group supports. This review did not independently access Windows checkpoint bytes or
inspect the ZIP's contents. The displayed successful exports follow checksum-verifying
code; a read-only local check is included below for persisted-file verification.

## Notebook Markdown edit

Replace only the **Status** paragraph in the first Markdown cell with:

```markdown
**Status:** completed RealWaste CUDA foundations study. Matched tuning, three-seed comparisons, the paired warmup ablation and model/prediction exports are complete for `study_223d9b170280de72`. Test was not evaluated; CPU deployment benchmarking and trust analyses remain pending. Each table or figure has its own display cell.
```

Retain every code cell and output. Save with Ctrl+S; Markdown edits do not require a
training rerun. The opening template's statement about an unexecuted notebook was
historical and should not describe the committed executed notebook.

The early `shared_data_checked_method_experiments_pending` readiness output is
correct for the point where it was created. Do not manually rewrite that JSON or its
output. Final completion belongs to `study_223d9b170280de72/completion.json` with
status `foundations_validation_complete_test_not_evaluated`.

The normalization display rounds values; exact statistics remain in metadata. Its
comment may be clarified to `# Display channel statistics; full precision remains in metadata`.

Gaps or out-of-order execution counters alone do not invalidate results: the paired
state/order checks, saved trial records and selected outputs are consistent. Preserve
the completed evidence; a full rerun is not needed just to renumber counters.

## Decisions supported by the results

- The common full-recipe CNN improves mean validation macro F1 by 0.038226 over
  the tuned pooled MLP. The MLP remains a useful simple baseline with higher mean
  textile recall in this comparison.
- The no-warmup condition has the highest observed mean F1. Its paired effect is
  +0.005269 ± 0.006362 sample SD: positive for two seeds, negative for one, with
  unchanged textile recall within each pair. It does not establish a general benefit.
- Keep the named full-recipe CNN as the common downstream control and retain the
  ablation as its own condition. Do not silently change teammates' controls after
  seeing the ablation; every downstream run must state its recipe and checkpoint.
- No foundation condition meets the 70% textile-recall requirement. Record the
  failure and carry it into trust/mitigation and the final recommendation; do not
  retune the frozen cap, resolution or budgets to conceal it.
- Training-loop seconds include validation and image loading. Individual state MB
  excludes the full deployed package. Neither establishes reference-CPU compliance.
- Three seeds are repeated training runs on the same 710 validation images, not
  2,130 independent observations. Validation is also used for tuning; final test
  generalization remains a separate, later team freeze.

## Files to keep and commit

Keep the executed `notebooks/01_foundations.ipynb`, all six new foundations source
modules, `tests/test_foundations.py`, the full updated README and current guides.
Keep and commit all current `results/foundations/` CSV/JSON evidence and PNG figures,
including:

- shared readiness/input-identity files;
- `study_223d9b170280de72/study.json` and raw input hashes;
- all 11 `runs/<run_id>/` records, including both nonselected LR trials;
- run histories, validation predictions/audits/metrics, and the nine holdout exports;
- diagnostic records, tuning trials/selection, metric/group/ablation tables;
- checkpoint registry, confusion counts, all eight saved figures, completion and
  handoff-bundle records.

`started.json` is provenance and remains beside each completed `run.json`.
CSV and JSON pairs are intentional. No current foundations output shown by this
review requires deletion. An unexpected study or incomplete run must be inspected
before removal; do not delete by filename pattern.

Retain locally and share outside Git: the data directory, all pilot and foundations
checkpoints, and `checkpoints/foundations/handoff_223d9b170280de72.zip`. Nonselected
trial checkpoints are still required for cache verification. Environments and Python
caches are ignored. Old downloaded installation ZIPs and this review PDF do not need
to be added to the repo; retain them outside the project if desired.

The previous review UI files and old `duplicate_review_pairs_000_002` and
`duplicate_review_decisions` files were retired during notebook 00. They do not need
another cleanup if already removed. Keep the current `visual_review_evidence`,
`duplicate_exclusions` and `reviewed_pairs.png` preparation evidence.

## Read-only saved-artifact check

From the repository root with the project .venv active, run this single PowerShell
block. It verifies the 11 completed run records and referenced artifact hashes, nine
holdout records, study/completion identities and the portable ZIP checksum. It does
not load images, retrain models or rewrite results. This command was checked on a
constructed complete study and correctly rejected a changed prediction file; run it
on the original machine to verify the actual saved study.

```powershell
@'
import json
from pathlib import Path
from src.artifacts import verify_record
from src.preparation import file_sha256, object_sha256

root = Path.cwd().resolve()
folder = root / 'results' / 'foundations' / 'study_223d9b170280de72'
study = json.loads((folder / 'study.json').read_text(encoding = 'utf-8'))
assert object_sha256(study['signature_data']) == study['signature']
assert study['signature'].startswith('223d9b170280de72')
completion = json.loads((folder / 'completion.json').read_text(encoding = 'utf-8'))
assert completion['study_signature'] == study['signature']
assert completion['status'] == 'foundations_validation_complete_test_not_evaluated'
assert completion['final_runs'] == 9 and completion['test_predictions'] is False
assert completion['validation_images_per_seed'] == 710
assert completion['holdout_images_per_seed'] == 473
runs = sorted((folder / 'runs').glob('*/run.json'))
assert len(runs) == 11, f'Expected 11 complete fits, found {len(runs)}'
for path in runs:
    saved = json.loads(path.read_text(encoding = 'utf-8'))
    expected = object_sha256({'study': study['signature'], 'config': saved['config']})
    verify_record(path, root, expected)
holdouts = sorted((folder / 'runs').glob('*/holdout_export.json'))
assert len(holdouts) == 9, f'Expected 9 holdout exports, found {len(holdouts)}'
for path in holdouts:
    saved = json.loads((path.parent / 'run.json').read_text(encoding = 'utf-8'))
    expected = object_sha256({
        'run_signature': saved['signature'], 'split': 'holdout',
        'raw_inputs': study['signature_data']['raw_inputs_sha256'],
    })
    verify_record(path, root, expected)
bundle = json.loads((folder / 'handoff_bundle.json').read_text(encoding = 'utf-8'))
assert file_sha256(root / bundle['path']) == bundle['sha256']
print('OK: 11 run records, 9 holdout records, completion and handoff ZIP verified.')
'@ | python -
```

Then inspect staging:

```powershell
git status --short
git add README.md docs src tests notebooks/01_foundations.ipynb results/foundations
git diff --cached --check
git diff --cached --stat
git diff --cached --name-only
git ls-files --cached -- data checkpoints .venv
git ls-files --cached -- '*.pt' '*.pth' '*.safetensors' '*.ckpt' '*.zip' '*.pyc'
```

The final two commands should list no data, model/bundle binaries, environment or
Python caches. If a path appears, unstage that exact new file and inspect why it was
added. Ignored files already tracked require deliberate removal from Git's index;
that is separate from deleting local files. Review the staged path list for any
unrelated teammate work before committing.

## Suggested commit

Title:

```text
2026-12-08 - Complete foundations training and document three-seed validation results
```

Body:

```text
- Implement the pooled MLP, shared scratch CNN and paired warmup ablation with a frozen ten-epoch training protocol.
- Tune both architectures at two learning rates with seed 0, select LR 0.001 from validation and reuse the selected seed-0 checkpoints.
- Complete 11 unique CUDA fits and nine final runs across seeds 0, 1 and 2, verifying matched CNN initialization and image ordering.
- Export histories, aligned validation and post-selection holdout predictions, per-material contrast audits, Wilson intervals, seed summaries and eight figures.
- Register checkpoints and a portable handoff bundle with artifact hashes while keeping data and model binaries outside Git.
- Record mean validation macro F1 of 0.520345 for the MLP, 0.558571 for the CNN and 0.563841 without warmup; retain the mixed-sign paired ablation result.
- Document that every foundation condition misses the fixed 70 percent textile recall requirement and preserve the full-recipe CNN as the downstream control.
- Validate 54 unit tests and four utility checks, review the executed notebook and update the full README, contracts and handoff guides.
- Keep CPU deployment benchmarking, trust analyses and the final team test campaign pending.
```

Use the actual local commit date if committing on a later day. Do not backdate.

## Suggested PR

Title: Complete foundations comparisons and publish validation evidence

```markdown
Complete the shared foundations study with a tuned pooled MLP, scratch CNN and paired warmup ablation. The frozen protocol produces 11 ten-epoch fits and nine final three-seed run records, reusing selected seed-0 trials.

- Export aligned validation/holdout predictions, histories, per-material contrast audits, Wilson intervals, seed summaries, figures and a hashed checkpoint registry.
- Record mean validation macro F1 of 0.520345 (MLP), 0.558571 (CNN) and 0.563841 (no warmup). The ablation effect is small and mixed across seeds; no condition meets 70% textile recall.
- Update the README and shared guides with measured results, limitations and checkpoint transfer instructions. Keep data and model binaries outside Git.

Validation: 54 unit tests and four utility checks passed; the executed 22-page notebook export was reviewed for protocol, results and Markdown consistency. Persisted artifact checks are provided for local execution.

CPU end-to-end deployment benchmarks, trust work and the final team test campaign remain pending. No test model performance is reported.
```
