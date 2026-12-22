"""Recompute the illustrated per-instance matches, without CUDA or checkpoints."""
import argparse
import csv
import json
import math
from pathlib import Path

from pycocotools import mask as coco

from rgbd_seg.course_submission import validate_csv

RESULTS = Path(__file__).resolve().parents[1] / 'results'
STAGES = ('S0', 'S1', 'S4')


def best_iou(target, predictions):
    """Match full-resolution masks. The crops in the README are for display."""
    masks = [p['segmentation'] for p in predictions if p['score'] >= 0.50]
    if not masks:
        return 0.0
    return float(coco.iou(masks, [target], [0]).max())


def read_predictions(path, ids):
    validate_csv(path, ids)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return {int(row['image_id']): json.loads(row['PredictionString'])
                for row in csv.DictReader(stream)}


def compare(cases, submission=None):
    ids = list(dict.fromkeys(c['image_id'] for c in cases))
    paths = {s: RESULTS / 'predictions' / (s + '.csv') for s in STAGES}
    if submission is not None:
        paths['New'] = submission
    predictions = {s: read_predictions(p, ids) for s, p in paths.items()}
    rows = []
    for case in cases:
        mask = case['segmentation']
        if int(coco.area(mask)) != case['area']:
            raise ValueError(f"GT area mismatch for {case['annotation_id']}")
        scores = {s: best_iou(mask, data[case['image_id']])
                  for s, data in predictions.items()}
        for stage in STAGES:
            if not math.isclose(scores[stage], case['best_iou'][stage], abs_tol=1e-9):
                raise ValueError(f"Sample mismatch for {case['annotation_id']} / {stage}")
        rows.append(scores)
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--submission', type=Path,
                     help='Optional predictions for images 202532007 and 202553006 in that order')
    args = cli.parse_args()
    cases = json.loads((RESULTS / 'cases.json').read_text(encoding='utf-8'))
    rows = compare(cases, args.submission)
    print('Full-mask IoU at confidence >= 0.50. A * marks an unmatched target (IoU < 0.50).')
    print(f"{'Case':10} {'Annotation ID':>14} {'Area':>6}",
          ' '.join(f'{name:>8}' for name in rows[0]))
    for case, scores in zip(cases, rows):
        values = [f"{iou:7.4f}{'*' if iou < 0.5 else ' '}" for iou in scores.values()]
        print(f"{case['name']:10} {case['annotation_id']:14} {case['area']:6}", ' '.join(values))
    print('Saved examples verified. Dataset AP is reported separately in results/metrics.csv.')


if __name__ == '__main__':
    main()
