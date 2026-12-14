# Sort or Escalate: Reliable Waste Classification Under a Laptop CPU Budget

**Can a laptop recognize at least 70% of textiles in a nine-material waste stream while staying within a fixed CPU and storage budget?** Team MVPs studied this question for AIGC 5500 at Humber Polytechnic.

We recommend a **supervised classroom trial** of a fully fine-tuned, temperature-calibrated ResNet-18 with a higher decision weight for textiles. An operator makes the final call. The model met all four validation limits across three seeds. It missed half of the six low-contrast test textiles on average, so we would keep it out of autonomous sorting.

[Report](docs/Report.pdf) · [Slides](docs/Slides.pdf) · [Master notebook](notebooks/final_project.ipynb) · [Model card](MODEL_CARD.md) · [Approved brief and results](BRIEF.md)

## Video presentation

| | |
| --- | --- |
| **Presenter** | Eric Ly |
| **Length** | 19:20 minutes |
| **Link** | [Watch the video on Humber OneDrive](https://humberital-my.sharepoint.com/:v:/r/personal/n10036594_humber_ca/_layouts/15/stream.aspx?id=%2Fpersonal%2Fn10036594_humber_ca%2FDocuments%2FAIGC-5500%20Final%20Video%20Presentation.mp4&nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&share=cQpmC_h7Gq24RLPUKgR7OtLcEgUCAk9pLMLbtHDOARxIQjpq0g) |

## Reproduce the submission

Use a fresh clone, 64-bit Python 3.12 and a short local path. From the repository root in PowerShell, run the following commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q tests --tb=short
```

On Linux use `python3.12 -m venv .venv` and `.venv/bin/python`. The review environment pins CPU PyTorch and torchvision. Keep GPU training environments separate.

Open [final_project.ipynb](notebooks/final_project.ipynb) in VS Code with the Jupyter extension, select this environment as the kernel, restart it and choose **Run All**. Close any PDF viewers locking the output files. The notebook reads committed predictions, timing traces, audit records and sample figures. It needs no CUDA device, raw photographs or model checkpoints. It verifies the frozen choice, rebuilds [the candidate comparison](results/master/candidate_budget.csv) and [final decision](results/master/final_decision.csv), writes [the report tables](results/master/report/) and regenerates both PDFs. Section 7.4 displays all 22 candidates together. No test inference runs during this process.

The suite checks shared input setup in 01–04, executes the evidence cells of 05 and 06 in separate processes and rebuilds the master exports in a temporary directory. On memory-constrained laptops close other kernels first. See [the review guide](docs/team_notebook_quickstart.md) for individual tests and file integrity checks.

## Decision against the approved budget

We applied all four requirements in each seed. The table uses the slowest repeat for each latency statistic. The policy makes a direct prediction. A deferred textile would count as a miss.

| Measure | Limit | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|---:|
| Validation textile hits out of 47 | ≥33 | 36 | 39 | 36 |
| Validation textile recall | ≥70% | 76.60% | 82.98% | 76.60% |
| Serialized state, decimal MB | ≤50 | 44.81 | 44.81 | 44.81 |
| Median latency, ms | ≤25 | 17.76 | 7.82 | 9.66 |
| P95 latency, ms | ≤50 | 27.50 | 9.16 | 11.85 |

The [reference laptop](results/trust/reference_weighted_20261213T082037Z/) used an Intel Core Ultra 7 155U, Windows 11 and 32 GB RAM. Each fresh process used one thread, batch one, 30 warm-ups and 300 timed inputs. Timing covers decoded RGB through decision. Peak resident process memory reached 272.63 MB. The 50 MB constraint covers serialized weights and buffers.

[All 22 candidates](results/master/report/budget.csv) include one full reference validation, 12 comparisons with MSI validation and reference subset timing, and nine paths without a complete reference cost assessment. Missing evidence cannot qualify a path. The label-aware oracle serves only as an upper bound.

## What the experiments showed

| Study | Finding on validation |
|---|---|
| [Foundations](notebooks/01_foundations.ipynb) | The scratch CNN raised macro F1 from 52.03% to 55.86%. It found 7, 7 and 4 textiles. Removing warm-up left these counts unchanged. |
| [Adaptation](notebooks/02_adaptation.ipynb) | Full fine-tuning reached 82.30% macro F1 against 68.96% for random initialization. Low-rank adaptation trained 279,561 parameters and reached 79.55%. |
| [Generated data](notebooks/03_generated_data.ipynb) | Repeating real textiles gave 36.88% recall, compared with 21.28% for generated additions and 12.77% for no additions. |
| [Decision layer](notebooks/04_decision_layer.ipynb) | The learned router always escalated. Direct ResNet saved 4.35 ms in the MSI replay. The corrected analysis fits policies on holdout and scores them on validation. |
| [Compression](notebooks/05_compression_cost.ipynb) | Per-channel INT8 used 11.32 MB but failed the recall floor in seed 0. The distilled student found zero textiles. |
| [Trust](notebooks/06_trust.ipynb) | Scaling reduced mean calibration error from 11.15% to 3.95%. Weighting the calibrated textile score by 5/3 raised mean recall from 72.34% to 78.72% and false-positive rate from 1.11% to 1.56%. |

The [frozen choice](results/trust/final_candidate_freeze.json) preceded the [single test campaign](results/final_test/frozen_weighted_d4a13f913378/). The three runs averaged 82.78% accuracy, 83.05% macro F1 and 76.67% textile recall. Hits were 37, 39 and 39 of the **same 50 textiles**. Each 95% Wilson interval includes recall below 70%. We did not use test results to choose a seed.

## Data and experiment provenance

Download [RealWaste from UCI](https://archive.ics.uci.edu/dataset/908/realwaste) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). For a separate training reproduction, store the archive as `data/raw/realwaste.zip` and extract to `data/raw/realwaste-main/RealWaste/`. Use [notebook 00](notebooks/00_data_preparation.ipynb) and the [preparation guide](docs/preparation_handoff.md) in a separate checkout, or supply the matching frozen manifest and metadata under `data/processed/realwaste/`. Original training used an RTX 3060 Laptop GPU for the CUDA experiments. The generated-data study used CPU. See [the execution contract](docs/notebook_contract.md) and [compression reproduction](COMPRESSION_REPRODUCTION.md).

- Archive SHA-256 `1ede08b32358ee62065bcc1c8cb47a2ece04e8dff5b1fb53342bb8750895b2f3`
- Manifest SHA-256 `ad533ed0c4e54cd31789b13ce265cbe0db9ca4b95600198397e30331c9cf3213`

The [audit](results/data_audit/) found no exact decoded-pixel duplicates. Six of 442 similar pairs received visual review. We excluded one confirmed repeated photograph, then withheld 70 training textiles. The 436 remaining pairs leave a possible overlap risk. Split seed 2026, training seeds 0, 1 and 2, 64 × 64 RGB and training-only normalization apply throughout.

| Split | Images | Textiles | Lowest contrast fifth | Use |
|---|---:|---:|---:|---|
| Train | 2,778 | 120 | 555 | Fit model weights |
| Holdout | 473 | 31 | 94 | Fit calibration, threshold and router |
| Validation | 710 | 47 | 142 | Compare candidates |
| Test | 720 | 50 | 144 | Evaluate the frozen choice once |

## Team contributions

| Member | Responsibility |
|---|---|
| Daniel Castillo | Team leader, shared preparation, training foundations, trust, integration of corrected routing and reference runs, frozen evaluation and reporting |
| Abhi Patel | Pretrained adaptation, low-rank implementation and random control |
| Bryan Jacome | Conditional generator, quality checks and augmentation comparison |
| Nouroz Ali | Decision layer, reward and routing experiments |
| Eric Ly | Student training, quantization, compression comparison and presentation |

## Sources and assistance

The [report, page 10](docs/Report.pdf) and component notebooks credit the course starter, methods and libraries. The team adapted the Module 07 generator and evaluation examples, including Kynkäänniemi et al. (2019), and used torchvision's ImageNet ResNet-18 weights. RealWaste photographs were resized and assembled into comparison and saliency figures. ChatGPT assisted with planning, implementation, debugging, numerical checks, drafting and slides. Claude supported initial adaptation work. The team owns the experimental decisions and interpretation.
