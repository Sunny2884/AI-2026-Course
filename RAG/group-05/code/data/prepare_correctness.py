import argparse
import json
import re
import string
from pathlib import Path

DEFAULT_RATIONALE_FILENAME = 'train_rationale_2k_05b.json'
CORRECTNESS_FILENAME = 'train_rationale_2k_05b_correct.npy'


def _normalize(value):
    table = str.maketrans(string.punctuation, ' ' * len(string.punctuation))
    return re.sub(r'\s+', ' ', str(value).lower().translate(table)).strip()


def rationale_supports_answers(answers, rationale):
    normalized = _normalize(rationale)
    return any(_normalize(answer) in normalized for answer in answers)


def write_correctness_file(data_root, dataset_name, rationale_filename=DEFAULT_RATIONALE_FILENAME):
    import numpy as np

    dataset_dir = Path(data_root) / dataset_name
    prepared_name = 'train_2k_class.json' if dataset_name == 'ASQA' else 'train_2k_noisy.json'
    records = [json.loads(line) for line in (dataset_dir / prepared_name).read_text(encoding='utf-8').splitlines() if line.strip()]
    rationales = [json.loads(line)['rationale'] for line in (dataset_dir / rationale_filename).read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(records) != len(rationales):
        raise ValueError(f'record/rationale count mismatch for {dataset_name}: {len(records)} != {len(rationales)}')
    labels = [rationale_supports_answers(record['answers'], rationale) for record, rationale in zip(records, rationales)]
    output = dataset_dir / CORRECTNESS_FILENAME
    np.save(output, np.asarray(labels, dtype=np.int8))
    return output


def main():
    datasets = ('PopQA', 'TriviaQA', 'NaturalQuestions', '2WikiMultiHopQA', 'ASQA')
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', required=True)
    parser.add_argument('--datasets', default=','.join(datasets))
    parser.add_argument('--rationale_filename', default=DEFAULT_RATIONALE_FILENAME)
    args = parser.parse_args()
    for name in [item.strip() for item in args.datasets.split(',') if item.strip()]:
        print(f'Wrote {write_correctness_file(args.data_root, name, args.rationale_filename)}')


if __name__ == '__main__':
    main()
