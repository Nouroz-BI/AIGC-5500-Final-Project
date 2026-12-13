# Execution and evidence contract

[The master notebook](../notebooks/final_project.ipynb) is the submission entry point. The component notebooks preserve the methods and study history. Run the master independently from the top. Running every component in order is an experiment reproduction and requires additional local artifacts.

| Notebook | Reads | Writes or verifies |
|---|---|---|
| 00 | UCI archive, raw images and CUDA pilot inputs | Audit, split manifest, metadata and preparation evidence |
| 01 | Frozen training and evaluation inputs | Baselines, ablation, model checkpoints and predictions |
| 02 | Same data and ImageNet weights | Adaptation study and random control |
| 03 | Frozen data and generator configuration | Quality diagnostics and augmentation comparison |
| 04 | Aligned development predictions | Holdout policy fit and corrected validation comparison |
| 05 | Committed compression and timing records | Verifies all 36 model-seed combinations and 72 benchmark repeats |
| 06 | Committed trust, reconciliation, reference and test records | Verifies identifiers, hashes, decisions, audit counts and frozen test results |
| final_project | Committed evidence and original figures | Rebuilds master tables and both PDFs |

## Boundaries

- Use the retained training set for optimization and normalization. The holdout fits temperatures, routing and the confidence rule. Validation informs model choice. Test records describe the one frozen campaign. Never repeat test inference for a documentation change.
- Split seed 2026 and training seeds 0, 1 and 2 have different purposes. Compare seeds on the same IDs and report the sample SD. Use within-group denominators. A deferred positive counts as a miss. Missing denominators stay undefined.
- A reference timing on a subset does not establish full validation parity. Retain all repeats and apply the worst value for each latency constraint per seed. Mark missing cost evidence explicitly.
- Preserve original run directories and the exact bytes of hashed evidence. The archived validation script differs from the later JSON serialization revision. Both versions have their own identities.
- The original routing experiment reversed split roles. Use [validation_v2](../results/decision_layer/validation_v2/) for the corrected fit and evaluation. The [archive](../results/archive/) preserves the earlier work without contributing to the final tables.

## Notebook style

Group related steps under numbered headings. Put assumptions next to the code that needs them, give each display its own cell and keep shared operations in Python modules. Explain meaningful checks with comments. Use single quotes and spaces around assignments and keyword arguments. Regenerate the master tables when a presentation field changes.
