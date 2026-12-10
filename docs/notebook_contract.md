# Notebook and shared-data contract

Daniel prepares data once. Every owner imports it; nobody imports/runs another notebook or recreates splits. The working code lives in src modules. Notebook 00 completed its real-data CUDA run and validated the frozen 64 × 64 handoff. The README records the measured pilot results, observed counts and manifest hash. Notebooks 01–06 share executable input/seed/readiness setup. Notebook 01 has completed its real-data method experiments; the other sections retain their owner implementation tasks.

Notebook 01 completed its foundations methods, CUDA training and exports in study
`223d9b170280de72`. The README records the reviewed three-seed validation results
and the unmet textile-recall requirement. Notebooks 02–06 retain their shared
ready setup and owner method tasks. See `docs/foundations_run_guide.md` for the full
foundations run and transferable checkpoint/prediction interfaces.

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

Each experiment notebook (01–06) uses the same seven numbered sections:

1. Setup and environment
2. Load the shared prepared data
3. Freeze the experiment protocol
4. Run a small correctness check
5. Tuning and three-seed runs
6. Export results and hand off
7. Interpretation and limitations

Use `**Owner:** Name` in the opening cell and state the actual implementation status. Keep experiment-specific instructions within the matching section, use the shared setup/import interface and preserve seeds and artifact names from configuration. A template or toy metric example is not an experimental result.

Preparation (00) follows the same numbered presentation with its own inventory, duplicate review, partition checks and resolution/freeze workflow. It produces the artifacts rather than loading them. The master has an explicit setup section and retains the instructor's component numbering (0–7), while consuming the same prepared artifacts and preserving the final test gate.

## Executable team starter

All six component notebooks use `src/experiment_data.py` and the same reviewed
manifest, normalization and source-archive identity pins. They expose
`train_records`, `holdout_records`, `validation_records`, corresponding datasets and
loaders, `CLASS_NAMES`, `CLASS_TO_INDEX`, `IMAGE_SIZE`, `NORMALIZATION`, `SEEDS` and
`DATA_IDENTITY`. The selected size and full-precision statistics come from the handoff.

`configure_seed(seed)` resets Python/NumPy/PyTorch and deterministic backend settings.
Call it before creating each run's model/optimizer. `make_loaders` creates independent
seeded generators, shuffles train only, uses zero workers and retains final batches.
Create fresh loaders for every independent trial/seed. The initial batch size is 64.

The common setup validates existing inputs and exports readiness evidence under the
owner's result folder. In notebook 01 it occurs in Section 4.1, before method work;
Run All additionally runs/verifies the full foundations study. The common setup checks
every development image path and samples one pixel hash per material per development
split, plus tensor shape, finiteness and identity alignment.
These 27 content checks do not repeat the full audit. Readiness reports are distinct
from model-performance results. See `docs/team_notebook_quickstart.md`.

## Frozen artifact format

The default folder is `data/processed/realwaste/` (ignored by Git). The reviewed run produced it through the actual audit, resolution pilots and validated export. Teammates receive these exact files outside Git; they do not manually mark provisional files frozen. It contains:

- `manifest.csv`: image_id, integer label, pixel_sha256, split, is_rare, low_contrast, contrast_resolution, plus audited inventory columns. Paths are relative to the documented raw image root. Keep excluded rows traceable; do not load them for model/generator training.
- `metadata.json`: schema_version 2; frozen true; class_names in src.config order; split_seed 2026; selected image_size; duplicate_audit with the applied policy and explicit partial visual-review coverage; resolution_decision with selected_size and evidence_path; normalization with RGB mean/std, fitted_on='train', image_count and image_size; split_sizes for train/holdout/val/test; manifest_file_sha256. The shared loader also accepts the earlier schema-1 contract for compatibility.

Also record source URL/license/archive checksum, image transform details, audit decisions, code/config versions and actual pilot evidence. The loader validates consistency, not the honesty of manually supplied evidence: audit files and the final freeze still require review. `manifest_file_sha256` hashes the CSV bytes. It differs deliberately from the canonical-record hash used in initial preparation; record both under unambiguous names if both are retained.

Use `from src.prepared_data import load_prepared_data`, then `prepared = load_prepared_data(PREPARED_DIR)`. Read `prepared.metadata` and `prepared.split('train')`, `prepared.split('holdout')`, `prepared.split('val')`. Frames are records. Wrap an individual split with `RealWasteDataset` from `src.image_data`, supplying the frozen size and normalization. That adapter is shared by the pilots and foundations. No image root is hardcoded to Daniel's computer.

Test is not returned by default. `allow_test=True` is reserved for the final team freeze, with a candidate registry and once-only evaluation log. It is an access safeguard, not proof of a single test evaluation. Audit-only image identity/group counts can be inspected during data preparation without computing test model performance.

If the loader fails because artifacts are absent, run notebook 00 through its real-data CUDA pilots and final export. Do not copy the provisional CSV into the final folder or fabricate metadata to bypass the gate. See `docs/preparation_handoff.md` for the complete run order, decision rationale, validation and commit instructions.

## Output contract

Follow docs/section1_plan.md: stable image IDs, fixed class order, exact manifest/config/checkpoint hashes, training hardware/time, code commit and dirty state, all seeds, histories, checkpoints and aligned holdout/validation logits/probabilities. Use CSV AND JSON for report tables. Calibration and routing fit holdout; validation chooses methods/settings; test does neither. Do not average away individual seed evidence.

## Commits and merges

Commit after one meaningful unit has been implemented and checked, often about 30–60 minutes of active coding, rather than at a fixed timer. Push each completed commit or before stopping. A small bug fix or a completed audit can justify a shorter interval; do not split a single change into token commits just for counts.

Open small PRs at shared handoffs: approval/setup; notebook/interface standardization; audited/frozen data and resolution; baseline/training results; ablation and report evidence. Merge tested handoffs when another owner needs them, not only when the entire project is done. Draft PRs can show work early; merge only when the PR's declared scope is actually complete.

Preserve meaningful commits with a normal merge commit rather than squashing the whole feature history. Include what changed, checks, available outputs and remaining limitations. Coordinate with teammates before editing shared config, data/evaluation interfaces or the master. Sync main before starting the next change, and finish/commit local work before merging upstream changes. Do not rewrite or backdate the first commit.

The rubric requires at least 20 commits across at least eight distinct days and at least three per member. Every member must contribute meaningful work; Daniel cannot satisfy their contribution requirement by committing all their section templates/implementations for them. Check complete branch/merged history and document reality. Commit timestamps must reflect actual work; never backdate or change authorship to meet the rule.

## Template provenance

Prepared with assistance from OpenAI ChatGPT, building on the instructor's starter layout and the approved scope. Owners review, implement, execute and defend their own sections.
