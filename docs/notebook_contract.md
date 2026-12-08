# Notebook and shared-data contract

Daniel prepares data once. Every owner imports it; nobody imports/runs another notebook or recreates splits. The working code lives in src modules. Development templates are not completed experiments. No real artifacts, selected resolution or model results are created by this template change.

## Layout and ownership

| Notebook | Owner and role |
|---|---|
| 00_data_preparation | Daniel: inventory/audit, resolution pilots, final preparation |
| 01_foundations | Daniel: baseline, scratch CNN, recipe ablation |
| 02_adaptation | Abhi: pretrained adaptation and random control |
| 03_generated_data | Bryan: conditional VAE and downstream controls |
| 04_decision_layer | Nouroz: routing, rules and reward/collapse audit |
| 05_compression_cost | Eric: distillation/control, quantization and shared CPU benchmark |
| 06_trust | Daniel with owner support: calibration, audits, mitigation and recommendation |
| final_project | Daniel: mandatory final reproduction entry point calling the same src functions |

Each experiment notebook follows setup → prepared-data import → frozen protocol → correctness check → equal tuning/three-seed experiments → saved outputs → interpretation/limitations. Preparation has its own audit workflow.

## Frozen artifact format

The default folder is `data/processed/realwaste/` (ignored by Git). It will be produced after the actual audit and resolution pilots, not by manually marking provisional files frozen. It contains:

- `manifest.csv`: image_id, integer label, pixel_sha256, split, is_rare, low_contrast, contrast_resolution, plus audited inventory columns. Paths are relative to the documented raw image root. Keep excluded rows traceable; do not load them for model/generator training.
- `metadata.json`: schema_version 1; frozen true; class_names in src.config order; split_seed 2026; selected image_size; duplicate_review_complete true; resolution_decision with selected_size and evidence_path; normalization with RGB mean/std and fitted_on='train'; split_sizes for train/holdout/val/test; manifest_file_sha256.

Also record source URL/license/archive checksum, image transform details, audit decisions, code/config versions and actual pilot evidence. The loader validates consistency, not the honesty of manually supplied evidence: audit files and the final freeze still require review. `manifest_file_sha256` hashes the CSV bytes. It differs deliberately from the canonical-record hash used in initial preparation; record both under unambiguous names if both are retained.

Use `from src.prepared_data import load_prepared_data`, then `prepared = load_prepared_data(PREPARED_DIR)`. Read `prepared.metadata` and `prepared.split('train')`, `prepared.split('holdout')`, `prepared.split('val')`. Frames are records, NOT image tensors/DataLoaders: the shared image Dataset/transform adapter will be implemented after resolution selection. No image root is hardcoded to Daniel's computer.

Test is not returned by default. `allow_test=True` is reserved for the final team freeze, with a candidate registry and once-only evaluation log. It is an access safeguard, not proof of a single test evaluation. Audit-only image identity/group counts can be inspected during data preparation without computing test model performance.

If the loader fails because artifacts are absent, that is expected now. Do not copy the provisional CSV into the final folder or fabricate metadata to bypass the gate. Owner implementation work can proceed against the documented interfaces while Daniel completes the audit/pilots.

## Output contract

Follow docs/section1_plan.md: stable image IDs, fixed class order, exact manifest/config/checkpoint hashes, training hardware/time, code commit and dirty state, all seeds, histories, checkpoints and aligned holdout/validation logits/probabilities. Use CSV AND JSON for report tables. Calibration and routing fit holdout; validation chooses methods/settings; test does neither. Do not average away individual seed evidence.

## Commits and merges

Commit after one meaningful unit has been implemented and checked, often about 30–60 minutes of active coding, rather than at a fixed timer. Push each completed commit or before stopping. A small bug fix or a completed audit can justify a shorter interval; do not split a single change into token commits just for counts.

Open small PRs at shared handoffs: approval/setup; notebook/interface standardization; audited/frozen data and resolution; baseline/training results; ablation and report evidence. Merge tested handoffs when another owner needs them, not only when the entire project is done. Draft PRs can show work early; merge only when the PR's declared scope is actually complete.

Preserve meaningful commits with a normal merge commit rather than squashing the whole feature history. Include what changed, checks, available outputs and remaining limitations. Coordinate with teammates before editing shared config, data/evaluation interfaces or the master. Sync main before starting the next change, and finish/commit local work before merging upstream changes. Do not rewrite or backdate the first commit.

The rubric requires at least 20 commits across at least eight distinct days and at least three per member. Every member must contribute meaningful work; Daniel cannot satisfy their contribution requirement by committing all their section templates/implementations for them. Check complete branch/merged history and document reality. Commit timestamps must reflect actual work; never backdate or change authorship to meet the rule.

## Template provenance

Prepared with assistance from OpenAI ChatGPT, building on the instructor's starter layout and the approved scope. Owners review, implement, execute and defend their own sections.
