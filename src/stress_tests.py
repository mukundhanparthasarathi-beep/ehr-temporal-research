"""Prespecified exploratory interventions; never used to select checkpoints."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from .inference import predict_records,intervene
from .experiments import MODELS
from .generate_data import generate, mechanism
from .utils import read_config

def run(cfg):
    torch.set_num_threads(cfg['threads'])
    root=Path(cfg['output'])
    rows=[]
    for scenario in ('frequency','order','gap'):
        records=json.loads((root/'data'/f'{scenario}.json').read_text())
        test_ids=set(json.loads((root/'data'/f'{scenario}_split.json').read_text())['test'])
        selected=[r for r in records if r['patient_id'] in test_ids][:200]
        for intervention in ('swap_order','short_gap','long_gap'):
            changed=[intervene(r,swap=intervention=='swap_order',pair_gap=5 if intervention=='short_gap' else 50 if intervention=='long_gap' else None) for r in selected]
            oracle=np.array([(cfg['positive_probability'] if mechanism(b['events'],b['times'],scenario) else cfg['noise'])-(cfg['positive_probability'] if mechanism(a['events'],a['times'],scenario) else cfg['noise']) for a,b in zip(selected,changed)])
            for model in MODELS:
                a,_=predict_records(root,scenario,model,selected,cfg['seeds'])
                b,_=predict_records(root,scenario,model,changed,cfg['seeds'])
                delta=b-a
                active=np.abs(oracle)>.01
                rows.append(dict(scenario=scenario,model=model,intervention=intervention,n=len(a),
                    mean_absolute_change=float(np.abs(delta).mean()),oracle_delta_mae=float(np.abs(delta-oracle).mean()),
                    changed_oracle_n=int(active.sum()),direction_accuracy=float((np.sign(delta[active])==np.sign(oracle[active])).mean()) if active.any() else None))
    pd.DataFrame(rows).to_csv(root/'tables/interventions.csv',index=False)
    stress=[]
    for noise,positive in [(0.1,.8),(.25,.65),(.02,.25)]:
        records=generate(1000,cfg['data_seed']+900,'gap',noise,positive)
        y=np.array([r['label'] for r in records])
        for model in MODELS:
            p,_=predict_records(root,'gap',model,records,cfg['seeds'])
            stress.append(dict(model=model,negative_probability=noise,positive_probability=positive,
                              prevalence=float(y.mean()),auroc=roc_auc_score(y,p),auprc=average_precision_score(y,p),brier=brier_score_loss(y,p)))
    pd.DataFrame(stress).to_csv(root/'tables/noise_prevalence_stress.csv',index=False)
    print('Intervention and noise/prevalence stress tests complete.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/cpu.yaml')
    run(read_config(p.parse_args().config))
