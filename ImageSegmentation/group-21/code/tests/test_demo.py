import json
import unittest

from demo import RESULTS, best_iou, compare


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = json.loads((RESULTS / 'cases.json').read_text(encoding='utf-8'))

    def test_examples_and_new_predictions(self):
        rows = compare(self.cases, RESULTS / 'predictions' / 'S4.csv')
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(row['S4'], row['New'])
        self.assertLess(rows[0]['S1'], 0.5)
        self.assertGreater(rows[0]['S4'], 0.95)
        self.assertGreater(rows[1]['S4'], rows[1]['S1'])
        self.assertGreater(rows[2]['S1'], 0.5)
        self.assertLess(rows[2]['S4'], 0.5)

    def test_confidence_cutoff_and_empty_predictions(self):
        mask = self.cases[0]['segmentation']
        self.assertEqual(best_iou(mask, []), 0)
        for score, expected in ((0.4999, 0), (0.50, 1)):
            self.assertEqual(best_iou(mask, [{'segmentation': mask, 'score': score}]), expected)
