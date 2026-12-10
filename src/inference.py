from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
import joblib
from .models import build_model
from .dataset import EHRDataset, features
from .train import predict
from .generate_data import mechanism, validate_record

@lru_cache(maxsize=48)
def load_model(root,scenario,name,seed):
    path=Path(root)/'checkpoints'/f'{scenario}_{name}_{seed}'
    if name.endswith('_lr'):
        return joblib.load(str(path)+'.joblib')
    checkpoint=torch.load(str(path)+'.pt',map_location='cpu',weights_only=True)
    model=build_model(checkpoint['config'],checkpoint['use_time'])
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval()

def predict_records(root,scenario,name,records,seeds=(17,29,43)):
    for record in records: validate_record(record)
    all_p=[]
    for seed in seeds:
        model=load_model(str(Path(root).resolve()),scenario,name,seed)
        if name.endswith('_lr'):
            p=model.predict_proba(features(records,name=='temporal_lr'))[:,1]
        else:
            p=predict(model,EHRDataset(records))
        all_p.append(p)
    values=np.asarray(all_p)
    return values.mean(0),values.std(0,ddof=1) if len(seeds)>1 else np.zeros(len(records))

def intervene(record,swap=False,pair_gap=None):
    edited=dict(record,events=list(record['events']),times=list(record['times']))
    i,j=[edited['events'].index(c) for c in (1,2)]
    if swap:
        edited['events'][i],edited['events'][j]=edited['events'][j],edited['events'][i]
    if pair_gap is not None:
        if abs(i-j)!=1: raise ValueError('Marker pair must be adjacent for this intervention.')
        k=max(i,j)
        delta=float(pair_gap)-(edited['times'][k]-edited['times'][k-1])
        edited['times']=[t-delta if a<k else t for a,t in enumerate(edited['times'])]
    validate_record(edited)
    return edited
