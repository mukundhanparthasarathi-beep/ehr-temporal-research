"""Inspect saved-model predictions from the terminal, without a web server.

Run from the project folder: python -m src.terminal_demo --scenario gap
This performs inference only. It does not train or change any saved results.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .generate_data import mechanism
from .inference import intervene, predict_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', choices=['gap', 'order', 'frequency'], default='gap')
    parser.add_argument('--patient', type=int, default=0, help='Index in the held-out patient list')
    parser.add_argument('--show-events', action='store_true', help='Print event codes and timestamps')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / 'results'
    if not (root / 'manifest.json').exists():
        parser.error('Saved results are missing. Run the CPU experiment first.')
    cfg = json.loads((root / 'manifest.json').read_text())['config']
    records = json.loads((root / 'data' / f'{args.scenario}.json').read_text())
    ids = set(json.loads((root / 'data' / f'{args.scenario}_split.json').read_text())['test'])
    patients = [r for r in records if r['patient_id'] in ids]
    if not 0 <= args.patient < len(patients):
        parser.error(f'Patient index must be between 0 and {len(patients)-1}.')
    original = patients[args.patient]
    if args.scenario == 'order':
        histories = [original, intervene(original, swap=True)]
        columns = ['Original', 'A/B swapped']
    else:
        histories = [intervene(original, pair_gap=5), intervene(original, pair_gap=50)]
        columns = ['5-day gap', '50-day gap']

    torch.set_num_threads(2)
    print('\nSYNTHETIC RESEARCH: saved-model inference, no dashboard or retraining')
    print(f"Task: {args.scenario}; patient: {original['patient_id']}; events: {len(original['events'])}")
    print(f"Averaging fitted seeds: {cfg['seeds']}")
    same_counts = sorted(histories[0]['events']) == sorted(histories[1]['events'])
    before_cutoff = all(max(r['times']) < r['cutoff'] for r in histories)
    if not same_counts or not before_cutoff:
        raise RuntimeError('Invalid comparison: counts changed or an input reached the cutoff.')
    print('CHECK: identical event counts; all input events precede day 0.')

    if args.show_events:
        for title, record in zip(columns, histories):
            print(f'\n{title}: token, day relative to prediction cutoff')
            for token, timestamp in zip(record['events'], record['times']):
                print(f'  {token:2d}  {timestamp:9.2f}')

    print(f"\n{'Model':<23}{columns[0]:>14}{columns[1]:>14}{'Change':>12}")
    print('-' * 63)
    models = [('counts_lr', 'Counts LR'), ('temporal_lr', 'Temporal LR'),
              ('order_transformer', 'Order transformer'), ('time_transformer', 'Time transformer')]
    for model, label in models:
        probabilities, _ = predict_records(root, args.scenario, model, histories, cfg['seeds'])
        if model == 'counts_lr' or (args.scenario != 'order' and model == 'order_transformer'):
            np.testing.assert_allclose(probabilities[0], probabilities[1], atol=1e-6, rtol=0)
        print(f'{label:<23}{probabilities[0]:>14.3f}{probabilities[1]:>14.3f}{probabilities[1]-probabilities[0]:>+12.3f}')
    oracle = [cfg['positive_probability'] if mechanism(r['events'], r['times'], args.scenario)
              else cfg['noise'] for r in histories]
    print(f"{'Known synthetic rule':<23}{oracle[0]:>14.3f}{oracle[1]:>14.3f}{oracle[1]-oracle[0]:>+12.3f}")
    print('\nCHECK: expected count/time invariances passed.')
    print('Probabilities describe an invented outcome, not cancer risk.')
    print('Temporal LR includes features tailored to the synthetic rules.')


if __name__ == '__main__':
    main()
