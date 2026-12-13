# Notebook 05: independent reproduction checkpoint

Original owner: Eric Ly. This additive refactor preserves the original experiment and notebook while reproducing its model preparation on a separate run. It uses the original source registry, checks the 21 checkpoint hashes, and retains the same student and quantization configurations. The six selected student models require eight total training fits. Quantization uses five train-only calibration batches. No test data is evaluated.

From the project root, with the existing environment active:

```powershell
python .\scripts\prepare_compression.py --check-only --device cuda
python .\scripts\prepare_compression.py --device cuda
```

Run the second command only after the first passes. This writes a new `results/compression_cost/run_repro_<id>/`, including validation and holdout predictions, comparison against original predictions, per-seed metrics, audits, new hash registry, model files and completion record. A failed/incomplete run is not a valid benchmark source. Do not replace `run_c1483d986a13`. Do not stage `.pt` files; they are ignored by the repository.

After reviewing the new run, transfer the scripts, frozen dataset, run registry and all run model files to the reference laptop. Run the benchmark from the repository root using the actual new run path:

```powershell
python .\scripts\reference_cpu_benchmark.py --run results/compression_cost/run_repro_<id> --check-only
python .\scripts\reference_cpu_benchmark.py --run results/compression_cost/run_repro_<id>
```

The second command checks the CPU name and Windows, then records two fresh-process repeats for each model with the original 330 validation IDs (30 warmups, 300 timed). Confirm Windows 11 Pro and 32 GB RAM independently. Benchmark parity is against the reproduced prediction exports, not the original artifacts. The reproduction may yield different results; don't combine original trust metrics and new model artifacts without re-evaluating or verifying their compatibility. The original trust notebook and final master are not updated by this checkpoint. Review all evidence before freezing a final candidate.

AI assistance: ChatGPT helped extract and refactor the existing Notebook 05 procedure and create the separated benchmark runner. The original implementation and results remain credited to Eric Ly. The team should review and execute this code before treating it as experimental evidence.
