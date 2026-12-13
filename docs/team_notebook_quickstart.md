# Review the submitted evidence

Use the [root setup](../README.md#reproduce-the-submission) in a clean checkout. The master reads saved evidence. It does not depend on a previous kernel or on local data. Avoid running research notebooks in a submission checkout.

## Diagnose an individual failure

In PowerShell from the root, use the project interpreter explicitly.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -c "import sys, torch, matplotlib, reportlab; print(sys.executable, torch.__version__)"
& $python -m pytest tests/test_evidence_notebooks.py -q -x --tb=short
```

The evidence tests start a fresh child process for each notebook. Close other kernels and large applications before retrying an allocation failure. A hash failure requires an integrity check even if a previous run ran out of memory.

```powershell
$archive = 'results/trust/reference_weighted_20261213T082037Z/executed_validation_script.py.txt'
git check-attr text -- $archive
Get-FileHash -Algorithm SHA256 -LiteralPath $archive
git status --short
```

The archived script must have the text attribute unset and SHA-256 `9717e8da85d56bace7171719e381cb4ad669e1c27d7ec64c3d1e84ab4d378e6c`. Compare with a fresh checkout if a local editor changed line endings. Preserve any uncommitted work. Never rewrite an expected hash to silence the check.

## Locate the numbers

- [Report tables](../results/master/report/) contain the formatted values. The three pairs of CSV and JSON exports in [master](../results/master/) retain numeric values for analysis.
- [Notebook 05](../notebooks/05_compression_cost.ipynb) explains why a repeated mismatch for one dynamic INT8 image limits the parity claim.
- [Notebook 06](../notebooks/06_trust.ipynb) separates the original stress study, reproduced predictions, full reference validation and final test.
- [Master Section 7.4](../notebooks/final_project.ipynb) displays the 22-row budget table and generates the report and slide PDFs. The test suite redirects both output directories to temporary storage.
