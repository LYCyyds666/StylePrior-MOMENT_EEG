"""Synthetic regression tests; no GPU, EEG samples or pretrained weights."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'revision' / 'engine'))
from combine_profiles import combine
from replay_endpoints import history, summary


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.old = np.array([[0.10, 0.90], [0.90, 0.10]], dtype=np.float32)
        self.cls = self.old.argmax(1)
        self.new = self.old.copy()
        self.new[0] = [0.101, 0.899]
        maximum = float(abs(self.new - self.old).max())
        self.signatures = patch.dict('replay_endpoints.SIGNATURES', {'fixture': ([2, 2], 1, maximum)})
        self.signatures.start()
        self.addCleanup(self.signatures.stop)

    def test_held_is_separate_from_current_device(self):
        self.assertEqual(history('fixture', self.new, self.old, self.cls)['historical_gate'], 'HELD')
        self.assertEqual(history('fixture', self.old, self.old, self.cls)['historical_gate'], 'PASS')
        self.assertEqual(summary(self.new, self.new, self.cls)['max_abs_error'], 0.0)

    def test_refuses_changed_class(self):
        self.new[0] = [0.9, 0.1]
        with self.assertRaisesRegex(ValueError, 'classes changed'):
            history('fixture', self.new, self.old, self.cls)

    def test_refuses_new_discrepancy_signature(self):
        self.new[1] = [0.88, 0.12]
        with self.assertRaisesRegex(ValueError, 'new historical discrepancy'):
            history('fixture', self.new, self.old, self.cls)

    def test_combines_only_matching_profiles(self):
        methods = ('linear', 'lora', 'full', 'adapter', 'source')
        unit = {'wall_seconds': [0.1] * 20}
        items = {m: {'device': 'fixture', 'within_subject_indices': [0, 1],
                     'measurements': {k: unit for k in (('source', 'STSA') if m == 'source' else (m,))}}
                 for m in methods}
        self.assertEqual(set(combine(items)['measurements']), set(methods) | {'STSA'})
        items['full']['within_subject_indices'] = [1, 0]
        with self.assertRaisesRegex(ValueError, 'mixed method, panel'):
            combine(items)


if __name__ == '__main__':
    unittest.main()
