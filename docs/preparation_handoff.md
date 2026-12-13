# Notebook 00: complete preparation and handoff

> **Historical run record.** This document describes the component at the time of development. For the submitted results, environment and run order, use the [current guide](../README.md).

## Scope and decisions

| Decision | Implementation and reason |
|---|---|
| Preserve raw images | Exclude records from the working inventory; never delete source images. |
| Handle duplicates consistently | Apply exact pixel groups and six documented visual decisions. Keep the lexicographically smallest image ID in each confirmed component. Reject label conflicts. |
| Retain visual justification | Notebook 3.3 displays all six reviewed pairs and saves `results/data_audit/reviewed_pairs.png`. Review tables bind decisions to image IDs and original pixel hashes. |
| State audit coverage honestly | Exact hashes cover the inventory; visual review covers six pairs. Other dHash matches remain unverified. No exhaustive visual-duplicate claim is made. |
| Derive actual counts | Per-material 60/10/15/remainder allocation is recomputed after exclusions; actual counts are checked and recorded alongside the proposal. |
| Keep textile scarcity controlled | Cap only the allocated textile training rows at 120. Mark surplus rows excluded without reallocating evaluation images. |
| Use one fixed partition | Split seed 2026 is distinct from training seeds 0, 1 and 2. Main methods import the frozen artifact. |
| Select resolution before comparisons | Run both predeclared three-epoch pilots on the MSI CUDA environment and apply the unchanged promotion rule. |
| Prevent held-out fitting | Train normalization and classifier weights use retained train only. Pilot selection uses validation. Pilots do not read holdout/test images for model predictions. |
| Match final group definitions | Recompute contrast at the selected resolution, rank the lowest floor(20%) within each split, and break ties by image ID. Preserve split identities. |
| Reuse shared implementation | `RealWasteDataset` and `ScratchCNN` are available for foundations. There is no notebook-to-notebook execution dependency. |
| Preserve reproducibility | Save archive, pixel, manifest, config, source, history and checkpoint hashes, seeds, hardware and software versions. Cache only matching verified pilot runs. |
| Protect an existing freeze | Reuse identical outputs; reject a different existing handoff. Never silently replace data after comparisons begin. |

The executed RealWaste run confirmed 2,778 train / 473 holdout / 710 validation /
720 test, plus 70 surplus training textiles. The working inventory contains 4,751
images after excluding Food Organics 82. Both CUDA pilots completed and selected
64 × 64 under the unchanged rule. The validated export exposes train, holdout and
validation to development consumers. See the README for measured metrics, times,
normalization and the frozen manifest hash.

## Files added or updated

- `notebooks/00_data_preparation.ipynb`: complete runnable workflow and rationale.
- `src/preparation.py`: duplicate handling, split checks, hashes, exports and brief update.
- `src/image_data.py`: shared image reader, train-only normalization and tensor Dataset.
- `src/models.py`: the agreed scratch CNN, reused in foundations.
- `src/resolution_pilots.py`: matched pilots, caching and fixed resolution selection.
- `src/prepared_data.py`: schema-2 loader with honest duplicate coverage; schema 1 remains supported.
- `src/config.py`: proposed sizes remain historical reference values; frozen metadata holds the selected resolution.
- Existing source modules retain the coding-style improvements already delivered.
- `tests/test_preparation_pipeline.py`: constructed-data preparation, model and pilot checks.
- README, notebook contract and Section 1 plan describe the actual implementation.

The retired duplicate reviewer and its dependency file are not needed. Keep any
existing audit CSV/JSON files as history; notebook 00 writes current evidence to
clearly named outputs and does not consult the old batch-review files.

## Run once on the real data

1. Extract the supplied archive into the repository root, merging folders and
   replacing the provided notebook/modules/docs. It does not replace notebook 01,
   your original raw images, BRIEF.md or existing result files.
2. Use the activated MSI project environment. Existing project dependencies are
   sufficient; no widget library or new annotation application is needed.
3. Check CUDA:

```powershell
python -c "import torch; print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

4. Open `00_data_preparation.ipynb`, select that `.venv` kernel and Run All.
   The default paths match the already-used `data/raw/realwaste.zip` and
   `data/raw/realwaste-main/RealWaste`. Adjust only those path variables if needed.
5. Inspect the static duplicate evidence, count-amendment table, both pilot results,
   selected resolution and final handoff message. Both GPU pilots are required by
   the existing brief. A CPU-only run stops at that stage rather than inventing a
   resolution result or treating CPU time as GPU time.
6. The final cell appends/replaces a marked preparation-evidence section in your
   existing BRIEF.md. It retains the approved budget, reward and proposal text.

The initial inventory is repeated once because the final notebook must reproduce
its own outputs. The earlier computed results are not claimed to be a complete
frozen artifact. Later identical reruns reuse the pilot evidence. Once data is
frozen, ordinary training in notebook 01 loads it without rerunning preparation.

## Outputs and handoff

Audit CSV/JSON tables and the static review figure are written under
`results/data_audit/`. Resolution histories, result JSON and decision evidence are
under `results/resolution_pilots/<signature>/`; checkpoint `.pt` files remain
ignored by Git. The candidate screen remains evidence, not an exclusion rule.

`data/processed/realwaste/manifest.csv` and `metadata.json` are the validated
schema-2 handoff. Raw and prepared data remain ignored by Git. Transfer the
matching raw dataset and frozen handoff between machines outside Git, preserving
the archive and manifest checksums. Other owners need the same updated `src` code.

Load from notebook 01 with the existing public API:

```python
from src.prepared_data import load_prepared_data

prepared = load_prepared_data(PROJECT_ROOT / 'data' / 'processed' / 'realwaste')
```

The metadata supplies `image_size`, `normalization`, `class_names` and the manifest
hash. `prepared.split('train')`, `prepared.split('holdout')` and
`prepared.split('val')` return record tables. `RealWasteDataset` wraps one such
table. Test access remains gated until the later final team freeze.

If an incomplete pilot cache or different frozen handoff is detected, inspect the
named output directory. Do not delete a freeze after comparisons have begun or
silently rerun selection against test results.

## Validation and practical limits

The preparation tests check deterministic duplicate components, contradictory
evidence, count changes, exact contrast membership, train-only normalization,
64/128 tensor/model compatibility, final exports, cache reuse/corruption and the
predeclared promotion-rule boundaries. Synthetic fixtures do not establish real
dataset model performance or real GPU timings.

The subsequently executed real-data notebook export was reviewed separately: all
18 code cells parse; no traceback or warning output appears; the actual split
counts, six-pair visual evidence, resolution flags and validated export agree.
The 64px and 128px pilot macro F1 values are 0.480258 and 0.465679; textile recalls
are 1/47 and 0/47. These resolution pilots do not satisfy the 70% textile recall
deployment requirement. Main comparisons and official CPU benchmarking remain
pending. The review did not independently rehash files on the training laptop.

Every code cell in notebook 00 was also executed twice on a disposable synthetic
image dataset using explicit CPU-only test overrides. This checked figures,
exports, brief update and cached rerun behavior. The host disallowed the TCP
transport needed to launch a Jupyter kernel, so code cells were executed directly
in notebook order. The delivered notebook contains no test overrides. The later
MSI CUDA run supplied the real-data outputs summarized above and in the README.

Run the checks from the repository root:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python tests/test_utils.py
```

The current requirements remain a development list. Freeze the verified reference
environment as required by the assignment before the final clean-clone rehearsal.

## Commit after a successful run

Remove the superseded `duplicate_review_decisions.csv/.json` and
`duplicate_review_pairs_000_002.csv/.json` files from `results/data_audit/`.
The current six decisions and their image hashes are preserved in
`visual_review_evidence.csv/.json`; the notebook contains the matching figure.
The root `Main` file is an empty historical placeholder and can be removed.

Retain current audit CSV/JSON pairs, the saved review figure and all pilot
CSV/JSON records. Keep the local raw/prepared data and `.pt` files outside Git.
Provisional split summaries remain useful evidence of the preparation sequence.

In BRIEF.md, retain the generated preparation-evidence block and the original
proposed counts. Remove obsolete status claims that pilots are unavailable or
that no model results exist; the resolution pilots are now measured results.
Preserve the approved rule, budgets, rewards and original scope history.

```powershell
git status --short
git add -A
git diff --cached --stat
git diff --cached --name-only
git commit -m "Complete RealWaste preparation and record resolution pilot results"
```

Only create the completion commit after verifying the local notebook outputs.
The existing `.gitignore` excludes raw/prepared data and `.pt` checkpoints. Keep
actual commit timestamps and ownership. Next implement the foundations notebook
against this handoff; do not claim final model comparisons are complete.
