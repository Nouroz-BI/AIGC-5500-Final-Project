"""Exercise the read-only evidence notebooks in isolated Python processes."""

import os
from pathlib import Path
import subprocess
import sys
import unittest
import tempfile
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]

# Keep large tables and Matplotlib state local to one notebook. Fail on the
# original exception so later cells never obscure a failed integrity check.
RUN_CELLS = """
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
notebook = json.loads(path.read_text(encoding = 'utf-8'))
scope = {'__name__': '__main__'}
count = 0
for index, cell in enumerate(notebook['cells'], start = 1):
    if cell['cell_type'] == 'code':
        source = ''.join(cell['source'])
        exec(compile(source, f'{path.name}:{index}', 'exec'), scope)
        count += 1
assert count > 0
exec(sys.argv[2], scope)
"""


class EvidenceNotebookTests(unittest.TestCase):
    def execute_notebook(self, filename, checks):
        environment = dict(os.environ, PYTHONOPTIMIZE = "0", MPLBACKEND = 'Agg', PYTHONUTF8 = '1', OMP_NUM_THREADS = '1')
        run = subprocess.run(
            [sys.executable, '-c', RUN_CELLS, str(ROOT / 'notebooks' / filename), checks],
            cwd = ROOT, env = environment, capture_output = True, text = True,
            encoding = 'utf-8', timeout = 240,
        )
        self.assertEqual(run.returncode, 0, run.stderr[-4000:])

    def test_compression_notebook_verifies_frozen_evidence(self):
        self.execute_notebook('05_compression_cost.ipynb', """
assert len(per_seed) == 36 and len(repeats) == 72
assert set(per_seed.seed) == {0, 1, 2}
assert per_seed.parity_mismatches.sum() == 2
assert protocol['data']['training_seeds'] == [0, 1, 2]
assert not completion['test_evaluated']
""")

    def test_trust_notebook_verifies_frozen_evidence(self):
        self.execute_notebook('06_trust.ipynb', """
assert len(validation) == 2130 and len(test) == 2160
assert len(repeats) == 6 and set(test.seed) == {0, 1, 2}
assert budget.validation_budget_pass.all()
assert test_metrics.test_recall_target_met.all()
assert test_metrics.sort_values('seed').textile_hits.tolist() == [37, 39, 39]
""")

    def test_master_rebuilds_submission_from_frozen_evidence(self):
        # Redirect every generated file so a test never overwrites the submission.
        with tempfile.TemporaryDirectory() as folder:
            paths = {
                'REALWASTE_EXPORT_DIR': str(Path(folder) / 'tables'),
                'REALWASTE_DOCUMENT_DIR': str(Path(folder) / 'docs'),
            }
            with patch.dict(os.environ, paths):
                self.execute_notebook('final_project.ipynb', """
assert len(candidate_summary) == len(tables['budget']) == 22
assert len(candidate_budget) == 66 and len(final_table) == 3
for path in MASTER_DIR.rglob('*.csv'):
    saved = RESULTS / 'master' / path.relative_to(MASTER_DIR)
    pd.testing.assert_frame_equal(pd.read_csv(path), pd.read_csv(saved), check_exact = False, rtol = 1e-9, atol = 1e-10)
for name in ('Report.pdf', 'Slides.pdf'):
    assert (document_folder / name).read_bytes().startswith(b'%PDF-')
""")
