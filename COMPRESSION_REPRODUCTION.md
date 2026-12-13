# Compression and reference evidence

Eric Ly developed the original student and quantization comparison. Daniel Castillo reproduced the comparison and integrated the reference-machine validation with the trust and test records. ChatGPT assisted with the extraction of the training and benchmark scripts.

## Review without training

Run [notebook 05](notebooks/05_compression_cost.ipynb) for the compression comparison, [06](notebooks/06_trust.ipynb) for the selected policy or [the master](notebooks/final_project.ipynb) for the combined decision. They use committed tables and traces.

| Record | Purpose |
|---|---|
| [Original run](results/compression_cost/run_c1483d986a13/) | Historical study and source registry |
| [Reproduction](results/compression_cost/run_repro_d4a13f913378/) | 12 methods across three seeds on the MSI |
| [Reference campaign](results/compression_cost/reference_cpu_20261213T072227Z/) | Two fresh processes per model and seed, 72 runs |
| [Reconciliation](results/trust/compression_reconciliation_d4a13f913378/) | Alignment of model identities, logits, calibration and decisions |
| [Weighted validation](results/trust/reference_weighted_20261213T082037Z/) | All 710 validation IDs per seed and six reference timing runs |
| [Final test](results/final_test/frozen_weighted_d4a13f913378/) | One campaign after selection, 720 IDs per seed |

Dynamic INT8 disagreed with the MSI prediction for Plastic_767.jpg at seed 0 in both reference repeats. This is one image observed twice. The faster per-channel model failed the seed-0 recall requirement. The selected direct FP32 policy matched all 2,130 weighted validation labels across machines.

## Independent development reproduction

Use a separate research checkout with the matching frozen data, 21 source checkpoints and a compatible CUDA environment. The CPU review lock does not install CUDA. Verify all hashes before training. The six selected students require eight fits including tuning. Static quantization uses five training batches.

```powershell
python .\scripts\prepare_compression.py --check-only --device cuda
python .\scripts\prepare_compression.py --device cuda
```

Proceed only after preflight succeeds. Use a new, completed run with its matching registry, predictions and local model binaries. On the reference laptop select the new run directory explicitly when prompted.

```powershell
$run = Read-Host 'Path to the independent completed reproduction directory'
python .\scripts\reference_cpu_benchmark.py --run $run --check-only
python .\scripts\reference_cpu_benchmark.py --run $run
```

The Windows 11 reference machine used a Core Ultra 7 155U with 32 GB RAM. The first 30 inputs warmed the process and the remaining 300 measured prediction time. Keep new runs separate. A different artifact requires fresh development evidence. Do not rerun the frozen test for a reproduction.
