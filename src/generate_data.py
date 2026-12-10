"""Mechanism-controlled synthetic histories. Tokens have no clinical meaning."""
import argparse
import numpy as np
from .utils import dump_json

VOCAB_SIZE = 24  # padding=0, marker diagnoses=1,2, other diagnoses/medications=3..23
MAX_LENGTH = 50
CUTOFF = 0.0

def mechanism(events, times, scenario):
    e, t = np.asarray(events), np.asarray(times)
    if scenario == 'frequency':
        return bool(np.sum(e == 3) >= 2)
    i, j = int(np.flatnonzero(e == 1)[0]), int(np.flatnonzero(e == 2)[0])
    if scenario == 'order':
        return i < j
    if scenario == 'gap':
        return abs(t[j] - t[i]) < 14
    raise ValueError(scenario)

def generate(n=5000, seed=2026, scenario='gap', noise=0.1, positive_probability=0.8):
    if scenario not in ('frequency', 'order', 'gap'):
        raise ValueError('Shuffled labels are applied independently inside each split.')
    if not 0 <= noise < positive_probability <= 1:
        raise ValueError('Require 0 <= noise < positive_probability <= 1')
    rng = np.random.default_rng(seed)
    label_rng = np.random.default_rng(seed + 100000)
    records = []
    for i in range(n):
        length = int(rng.integers(5, 51))
        events = rng.integers(3, VOCAB_SIZE, size=length)
        # Adjacent marker pair: orientation and duration independent of counts/length.
        start = int(rng.integers(0, length - 1))
        events[start:start+2] = [1, 2] if rng.random() < 0.5 else [2, 1]
        gaps = rng.lognormal(2.5, 0.8, size=length)
        gaps[start+1] = rng.uniform(1, 10) if rng.random() < 0.5 else rng.uniform(25, 70)
        times = np.cumsum(gaps)
        times -= times[-1] + rng.uniform(1, 30)
        active = mechanism(events, times, scenario)
        probability = positive_probability if active else noise
        label = int(label_rng.random() < probability)
        records.append(dict(patient_id=f'SYN-{i:06d}', events=events.tolist(),
                            times=times.tolist(), cutoff=0.0, outcome_time=180.0,
                            label=label, oracle_probability=probability))
    return records

def validate_record(r):
    e, t = np.asarray(r['events']), np.asarray(r['times'], dtype=float)
    if len(e) != len(t) or not 5 <= len(e) <= MAX_LENGTH:
        raise ValueError('Histories require 5-50 matching events and times.')
    if not np.isfinite(t).all() or not np.all(np.diff(t) > 0):
        raise ValueError('Times must be finite and strictly increasing.')
    if not np.isfinite(r['cutoff']) or not np.all(t < r['cutoff']):
        raise ValueError('All input events must precede the prediction cutoff.')
    if not np.equal(e, np.floor(e)).all() or not np.all((e >= 1) & (e < VOCAB_SIZE)):
        raise ValueError('Event codes must be integers 1..23.')
    if np.sum(e == 1) != 1 or np.sum(e == 2) != 1:
        raise ValueError('This synthetic benchmark requires one marker A and one marker B.')
    if 'outcome_time' in r and r['outcome_time'] <= r['cutoff']:
        raise ValueError('Outcome must follow cutoff.')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='data/synthetic_gap.json')
    p.add_argument('--n', type=int, default=5000)
    p.add_argument('--scenario', choices=['frequency','order','gap'], default='gap')
    args = p.parse_args()
    dump_json(args.output, generate(args.n, scenario=args.scenario))
