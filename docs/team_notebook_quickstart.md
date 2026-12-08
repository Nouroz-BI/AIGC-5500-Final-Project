# Team notebooks 01–06: shared data readiness

The owner starters are based on merged preparation commit
`ffb9f1fba04db43d542b1de5ffb02737ab793213`. Their common setup is implemented;
method training, tuning and comparisons remain each owner's work.

## Install the update

Extract the complete starter ZIP into the repository root, preserving its paths.
It contains six notebooks, `src/experiment_data.py`, its tests, the updated notebook
contract, this guide and the full updated README. The existing preparation modules
and completed notebook 00 are reused.

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\Team_Notebook_Starters_01_06.zip" -DestinationPath . -Force
python -m unittest discover -s tests -p "test_*.py" -v
python tests/test_utils.py
```

Expected checks: 39 unit tests and four original utility checks. Merge the checked
shared setup as a team handoff so every owner receives the same helper and notebooks.
Each owner works on their own branch and owned component afterward.

## Required local data

Receive Daniel's exact two frozen files outside Git:

- `data/processed/realwaste/manifest.csv`
- `data/processed/realwaste/metadata.json`

The raw directory must contain the nine material folders, by default under
`data/raw/realwaste-main/RealWaste/`. Edit the notebook's `IMAGE_ROOT` if necessary.
The notebook reads existing preparation artifacts; another notebook-00 run is not
needed for owner setup. The raw ZIP and pilot checkpoints are not required by these
data-readiness cells.

The helper pins the reviewed manifest, recorded source-archive identity and the
full-precision normalization dictionary from the selected 64px pilot. It compares
the archive identity in metadata; it does not rehash an archive on every run.

Manifest SHA-256:

```text
ad533ed0c4e54cd31789b13ce265cbe0db9ca4b95600198397e30331c9cf3213
```

## Run your notebook

Select the project `.venv` kernel and Run All in your notebook. CPU is sufficient
for these starter checks; CUDA is selected automatically when available for later
method work. A new kernel per notebook keeps each owner's variables independent.

| Notebook | Owner | Result folder |
|---|---|---|
| 01 foundations | Daniel | `results/foundations/` |
| 02 adaptation | Abhi | `results/adaptation/` |
| 03 generated data | Bryan | `results/generated_data/` |
| 04 decision layer | Nouroz | `results/decision_layer/` |
| 05 compression/cost | Eric | `results/compression_cost/` |
| 06 trust | Daniel, with owner support | `results/trust/` |

Expected shared values:

| Setting | Value |
|---|---|
| Image size | 64 × 64 RGB |
| Partition seed | 2026 |
| Comparison seeds | 0, 1, 2 |
| Initial readiness/tuning seed | 0 |
| Initial batch size | 64 |
| Loader workers | 0 |
| Shuffle | Train only |
| Train | 2,778 images, including 120 textiles |
| Holdout | 473 images, including 31 textiles |
| Validation | 710 images, including 47 textiles |
| Exposed splits | Train, holdout and validation |

The pipeline is the existing `RealWasteDataset`: EXIF-oriented RGB, bilinear square
resize, float32 scaling to [0, 1], then frozen training mean/std. Contrast flags and
labels are loaded from the manifest. Statistics and partitions are not fitted again.
The initial shared pipeline has no augmentation.

The cells expose ready-to-use `train_records`, `holdout_records`,
`validation_records`, corresponding datasets/loaders, `CLASS_NAMES`,
`CLASS_TO_INDEX`, `IMAGE_SIZE`, `NORMALIZATION`, `SEEDS` and `DATA_IDENTITY`.
Datasets decode images lazily rather than keeping the full image collection in RAM.

## What a successful readiness check establishes

Loading validates the existing manifest and checks that every development image
path exists. Section 4 checks one original image per material per development split
against its recorded decoded-pixel hash: 27 images total. It also checks normalized
tensor shapes, float32 dtype, finite values and manifest identity alignment.

Section 6 exports:

- `shared_data_checks.csv`
- `shared_data_checks.json`
- `data_readiness.json`

The report status is `shared_data_checked_method_experiments_pending`. It includes
data identities, exact normalization, seed/loader settings, sampled tensor
fingerprints, environment versions and shared-loader source hashes. Owners can
compare these reports to confirm they use the same handoff and sampled pipeline.
Component, owner and device fields naturally differ; input identities should agree.

The content check is sampled. It does not certify every raw file or produce model
scores. If a sampled pixel hash differs, check the identified source file and Pillow
version against the preparation environment. A different freeze or normalization
requires the original team handoff.

## Begin the owner's method

Keep the shared setup cells, tagged `shared_setup`, as the common interface. Add
method-specific code through shared `src` functions under the relevant sections.
The integration tests select the tagged setup cells, so future training cells are
not automatically executed by the smoke tests. Every delivered code cell is currently
part of shared readiness; owner method implementations remain pending.

For every independent run:

1. Confirm the method protocol and configuration before spending the full training budget.
2. Call `configure_seed(seed)` before constructing the model and optimizer.
3. Create fresh loaders with `make_loaders(datasets, seed = seed, batch_size = BATCH_SIZE)`.
4. Fit classifier/generator weights on retained training data. Policy/calibration
   fitting uses holdout under the component contract; validation selects settings.
5. Save the exact `DATA_IDENTITY`, method config, seed, checkpoint hash and aligned
   outputs. The `data_readiness` filenames are reserved for setup evidence.

The displayed classifier plan remains a proposal until confirmed before trials.
Generator and router objectives have separate method-specific settings. Pretrained
normalization or VAE pixel-space targets require explicit representation handling,
as explained in notebooks 02 and 03. Preserve the frozen resolution and split IDs.

Adaptation and generator development can begin with this handoff. Router fitting
later needs verified classifier predictions and CPU costs; distillation needs a
teacher; measured trust analyses need trained candidates. Official inference timing
still uses the designated reference CPU and its approved benchmark conditions.

## Verification performed for this delivery

The 39-test unittest suite and four utility checks pass on constructed inputs.
All six starters' shared code cells were executed directly in notebook order with
independent namespaces against an isolated constructed image dataset on CPU.
Only the constructed fixture's identity pins and CPU availability were substituted.
The six notebooks produced equal data identities, normalization and sample tensor
fingerprints. Notebook schema, Python parsing and formatting checks also pass.

The distributed notebooks retain the actual RealWaste pins and have empty outputs.
The team runs each owner's real-data readiness check locally. No new real-data
training result is claimed by this starter delivery.
