# Sort or Escalate: Reliable Waste Classification Under a Laptop CPU Budget

We classify RealWaste materials and study when to use a cheap model, an adapted model or human review. The approved client budgets are fixed: median latency ≤25 ms, p95 ≤50 ms, total saved inference weights/buffers ≤50 MB, and validation textile recall ≥70%.

## Current status and recommendation

Section 1 preparation is implemented: class-proportional partitions, train-only textile capping, contrast groups, inventory hashes, duplicate candidates and shared metrics with recall uncertainty. The data has not been downloaded or audited here, no models have been trained, and there is no deployment recommendation yet. The development notebooks explicitly distinguish working preparation from the remaining training implementation.

See [BRIEF.md](BRIEF.md) for approval conditions and [the Section 1 plan](docs/section1_plan.md) for milestones, dependencies, notebook design and output contracts. The submitted sign-off is preserved as historical evidence in `docs/scope_submitted_2026-12-03.md`; it is not the corrected current brief.

## Data and split policy

Download [RealWaste from UCI](https://archive.ics.uci.edu/dataset/908/realwaste), licensed CC BY 4.0, and extract the image archive outside version control under `data/raw/`. Record the source archive SHA-256. Point `00_data_preparation.ipynb` at the directory containing the nine material folders.

Planned counts are 2,778 training, 473 holdout, 710 validation and 721 test images, plus 70 excluded textile training images. The 120 training textiles represent 4.32% of training. Exact duplicates and possible near duplicates must be audited before a manifest is frozen; any resulting count change must be documented before comparisons. The second group is the lowest-20% contrast within each split, with image ID tie-breaking. Test performance is reserved for the final team freeze.

- Train fits classifier/generator/student weights and estimates input statistics.
- Holdout fits policy, calibration and thresholds on top of trained models.
- Validation supports pilots, tuning, model selection and audits.
- Test is evaluated once, after all team choices are frozen, for final candidates only.

## Local setup and checks

Use Python 3.12 and a fresh project environment. In PowerShell, from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p "test_data.py" -v
python -m unittest discover -s tests -p "test_evaluation.py" -v
python tests/test_utils.py
```

The requirements file is still the development starting list, not a verified final lock. Before training, confirm torch and torchvision are compatible and the GPU machine detects CUDA; use the official PyTorch installation instructions for the machine. Before submission replace requirements.txt with `python -m pip freeze > requirements.txt` from the verified reference environment and rehearse installation on the CPU laptop. Document any GPU-wheel installation difference instead of claiming one untested environment works everywhere.

## Notebook run order

1. `notebooks/00_data_preparation.ipynb`: inventory, duplicate review and provisional split/group counts. Real data is required. Resolution pilots and the final freeze are the next implementation milestone.
2. `notebooks/01_foundations.ipynb`: development template with a working metric check and the planned baseline/CNN/ablation sequence. Training functions are not implemented yet.
3. `notebooks/02_adaptation.ipynb` through `06_trust.ipynb`: standardized owner templates with the same frozen-data import interface. Method implementations belong to each owner.
4. `notebooks/final_project.ipynb`: the required master integration scaffold. Keep it; it is not yet an end-to-end reproduction notebook.

See [the notebook contract](docs/notebook_contract.md). The shared loader rejects missing/provisional artifacts and hides test by default; actual data preparation, the tensor Dataset adapter and the resolution pilots remain pending.

The final master must call the same modules and reproduce report tables/figures. It must not silently retrain a missing checkpoint or repeatedly score test during development. No measured runtime estimate is available yet.

## Hardware

| Purpose | Machine |
|---|---|
| Classifier/generator training | MSI, i7-12700H, RTX 3060 Laptop GPU 6 GB, 16 GB RAM, Windows 11 |
| All official inference costs | Intel Core Ultra 7 155U, 32 GB RAM, Windows 11 Pro, one CPU thread, batch 1 |

Record Python, torch, torchvision, driver and platform versions with each run. Transfer checkpoints outside Git and verify hashes. Benchmark on the same plugged-in machine, power mode and background-load conditions for every model.

## Results and validation

No experimental model results yet. Preparation verification: five split/identity tests, six evaluation/uncertainty tests and the four supplied utility checks pass on constructed inputs. Six additional handoff-loader checks pass on constructed artifacts. Notebook code cells parse; real-data execution and GPU/CPU model checks have not been performed. Full test command after installing development dependencies: `python -m pytest tests`.

## Changes relative to the starter

`src/utils.py` is unchanged. New `src/data.py` supports proportional per-class counts and excludes the surplus training textiles only AFTER allocating all four partitions, preserving evaluation IDs. New `src/evaluation.py` computes per-material recall, FPR, Wilson intervals and review-aware metrics within each slice. Empty denominators are null.

The starter timing helper measures forward passes only. Eric and Daniel must add the common official decoded-image-to-decision benchmark, including preprocessing and all invoked models, before reporting costs against the brief. Retain the starter helper for supplemental measurements rather than relabeling forward time as end-to-end latency.

## Contributions

| Piece | Owner |
|---|---|
| 1. Data, baseline and training foundations | Daniel Castillo |
| 2. Adaptation | Abhi Patel |
| 3. Generated data | Bryan Jacome |
| 4. Decision layer | Nouroz Ali |
| 5. Compression and cost | Eric Ly |
| 6. Trust and decision; master integration | Daniel Castillo, with audit support from all component owners |

## Presentation

The required 20–25 minute presentation has not yet been recorded. Before submission add the named presenter, actual duration and tested Humber OneDrive view link, plus slides and report PDFs. No link is claimed available at this stage.

## References and assistance

- Instructor's Blackboard starter: original master notebook, utility code and utility tests, used unchanged at this stage.
- Instructor feedback dated December 4, 2026: fixed budgets, resolution evidence, uncertainty/group audits, reward/collapse checks and ownership clarification.
- Single, S., Iranmanesh, S., & Raad, R. (2023). RealWaste. UCI Machine Learning Repository. https://doi.org/10.24432/C5SS4G.
- Torchvision ResNet-18 IMAGENET1K_V1 is the approved planned adaptation checkpoint; no checkpoint has been used in the preparation code.
- OpenAI ChatGPT assisted with planning, approval corrections, preparation modules, test cases, the frozen-data handoff loader and development notebook templates. Team members must review, execute and defend the implementation and results.
