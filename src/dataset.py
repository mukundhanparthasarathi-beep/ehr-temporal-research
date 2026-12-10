import numpy as np
import torch
from torch.utils.data import Dataset
from .generate_data import VOCAB_SIZE, MAX_LENGTH, validate_record

def patient_split(records, seed=11):
    ids = [r['patient_id'] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate patient IDs')
    ix = np.random.default_rng(seed).permutation(len(records))
    a, b = int(.7*len(ix)), int(.85*len(ix))
    return {'train': ix[:a], 'validation': ix[a:b], 'test': ix[b:]}

def encode(r):
    validate_record(r)
    n = len(r['events'])
    codes = np.zeros(MAX_LENGTH, dtype=np.int64)
    time = np.zeros((MAX_LENGTH, 2), dtype=np.float32)
    codes[:n] = r['events']
    t = np.asarray(r['times'])
    gaps = np.r_[0., np.diff(t)]
    # Day units and fixed log scaling: no statistics fit on validation/test.
    time[:n, 0] = np.log1p(gaps)/5.
    time[:n, 1] = np.log1p(r['cutoff']-t)/7.
    return codes, time

class EHRDataset(Dataset):
    def __init__(self, records):
        arrays = [encode(r) for r in records]
        self.codes = torch.tensor(np.stack([a[0] for a in arrays]))
        self.times = torch.tensor(np.stack([a[1] for a in arrays]))
        self.labels = torch.tensor([r.get('label',0) for r in records], dtype=torch.float32)
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        return self.codes[idx], self.times[idx], self.labels[idx]

def features(records, temporal=False):
    rows = []
    for r in records:
        validate_record(r)
        e, t = np.array(r['events']), np.array(r['times'])
        counts = np.bincount(e, minlength=VOCAB_SIZE)[1:].astype(float)
        if not temporal:
            rows.append(counts)
            continue
        gaps, age = np.diff(t), r['cutoff']-t
        recency = [np.log1p(age[e==c].min()) if np.any(e==c) else 8. for c in range(1,VOCAB_SIZE)]
        window = np.concatenate([np.bincount(e[age<=w],minlength=VOCAB_SIZE)[1:] for w in (30,90,365)])
        i, j = int(np.flatnonzero(e==1)[0]), int(np.flatnonzero(e==2)[0])
        # Mechanism-informed, deliberately strong comparator, not a generic EHR feature set.
        pair = [float(i<j), np.log1p(abs(t[j]-t[i])), float(abs(t[j]-t[i])<14), float(counts[2]>=2)]
        rows.append(np.r_[counts, recency, window, np.log1p([gaps.mean(),gaps.std(),gaps.min(),gaps.max(),t[-1]-t[0]]), pair])
    return np.asarray(rows)
