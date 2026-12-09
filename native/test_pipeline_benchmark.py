import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


NATIVE = Path(__file__).parent


class PipelineBenchmarkTests(unittest.TestCase):
    def _run(self, script, *extra):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'report.json'
            run = subprocess.run(
                [sys.executable, str(NATIVE / script), '--samples', '11', '--microbatch', '3',
                 '--repeat', '3', '--output', str(output), *extra],
                capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            return json.loads(output.read_text())

    def test_report_binds_reference_trace_and_actual_measurements(self):
        report = self._run('pipeline_benchmark.py')
        self.assertEqual(report['schema'], 2)
        self.assertEqual(report['workload']['samples'], 11)
        self.assertEqual(report['workload']['microbatch'], 3)
        self.assertEqual(report['workload']['dropout'], 0.)
        self.assertEqual(len(report['measurement']['wall_ms']), 3)
        self.assertGreater(report['measurement']['python_traced_peak_bytes'], 0)
        self.assertLessEqual(max(report['reference_max_abs_error'].values()), 1e-12)
        self.assertEqual(len(report['result']['events']), 16)
        self.assertEqual({event['parameter_version'] for event in report['result']['events']}, {0})
        self.assertIn('pipeline.py', report['source_sha256'])
        self.assertIn('training.py', report['source_sha256'])
        self.assertEqual(len(report['evaluation']['outputs']), 11)

    def test_dropout_run_is_reproducible_and_reports_eval_separately(self):
        first = self._run('pipeline_benchmark.py', '--dropout', '0.3', '--run-id', 'bench', '--step', '2')
        second = self._run('pipeline_benchmark.py', '--dropout', '0.3', '--run-id', 'bench', '--step', '2')
        self.assertEqual(first['workload']['dropout'], .3)
        self.assertEqual(first['workload']['run_id'], 'bench')
        self.assertEqual(first['workload']['step'], 2)
        self.assertEqual(first['result']['dropout_masks'], second['result']['dropout_masks'])
        self.assertEqual(first['result']['outputs'], second['result']['outputs'])
        self.assertEqual(first['result']['gradients'], second['result']['gradients'])
        # Training outputs with dropout differ from the dropout-free evaluation report.
        self.assertNotEqual(first['result']['outputs'], first['evaluation']['outputs'])
        self.assertEqual(first['result']['eval_outputs'], first['evaluation']['outputs'])
        self.assertTrue(any(m == 0. for mask in first['result']['dropout_masks'] for m in mask))

    def test_different_run_identity_yields_different_masks(self):
        a = self._run('pipeline_benchmark.py', '--dropout', '0.5', '--run-id', 'a')
        b = self._run('pipeline_benchmark.py', '--dropout', '0.5', '--run-id', 'b')
        self.assertNotEqual(a['result']['dropout_masks'], b['result']['dropout_masks'])

    def test_training_benchmark_dropout_and_evaluation(self):
        report = self._run('benchmark.py', '--dropout', '0.25', '--run-id', '42', '--step', '1')
        self.assertEqual(report['workload']['run_id'], 42)
        self.assertEqual(report['workload']['step'], 1)
        self.assertEqual(len(report['result']['dropout_masks']), 11)
        self.assertLessEqual(max(report['reference_max_abs_error'].values()), 1e-12)
        self.assertEqual(report['result']['eval_outputs'], report['evaluation']['outputs'])
        self.assertNotEqual(report['result']['outputs'], report['evaluation']['outputs'])


if __name__ == '__main__':
    unittest.main()
