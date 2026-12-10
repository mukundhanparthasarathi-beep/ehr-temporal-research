"""Run the locked experiment matrix. Test predictions only after validation selection."""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from .generate_data import generate
from .dataset import EHRDataset, features, patient_split
from .train import fit_transformer, fit_baseline, predict
from .evaluate import metrics, choose_threshold, paired_bootstrap
from .utils import read_config, dump_json, digest

MODELS=['counts_lr','temporal_lr','order_transformer','time_transformer']

def run(cfg):
    torch.set_num_threads(cfg['threads'])
    root=Path(cfg['output'])
    for name in ('tables','figures','checkpoints','predictions','histories','data'):
        (root/name).mkdir(parents=True,exist_ok=True)
    config_hash=digest(cfg)
    if (root/'manifest.json').exists():
        previous=json.loads((root/'manifest.json').read_text())
        if previous['config_hash']!=config_hash:
            raise ValueError('Output directory belongs to a different config. Choose a new output.')
    dump_json(root/'manifest.json',dict(config=cfg,config_hash=config_hash,python=sys.version,
              torch=torch.__version__,platform=platform.platform(),logical_cpus=os.cpu_count(),
              cuda_available=torch.cuda.is_available(),data_type='SYNTHETIC ONLY',
              inference='Fixed-cohort seed SD measures optimization variation, not population uncertainty.'))
    rows=[]
    for scenario in cfg['scenarios']:
        base='gap' if scenario=='shuffled' else scenario
        records=generate(cfg['n_patients'],cfg['data_seed'],base,cfg['noise'],cfg['positive_probability'])
        split=patient_split(records,cfg['split_seed'])
        if scenario=='shuffled':
            rng=np.random.default_rng(cfg['data_seed']+777)
            for ix in split.values():
                labels=rng.permutation([records[i]['label'] for i in ix])
                for i,y in zip(ix,labels):
                    records[i]['label']=int(y)
                    records[i].pop('oracle_probability',None)
        dump_json(root/'data'/f'{scenario}.json',records)
        dump_json(root/'data'/f'{scenario}_split.json',{k:[records[i]['patient_id'] for i in v] for k,v in split.items()})
        parts={k:[records[i] for i in ix] for k,ix in split.items()}
        datasets={k:EHRDataset(v) for k,v in parts.items()}
        y={k:d.labels.numpy() for k,d in datasets.items()}
        dump_json(root/'data'/f'{scenario}_audit.json',dict(data_hash=digest(records),
            sizes={k:len(v) for k,v in parts.items()},prevalence={k:float(v.mean()) for k,v in y.items()},
            latest_input_time=max(max(r['times']) for r in records),cutoff=0,outcome_time=180))
        cache={kind:{k:features(v,kind=='temporal_lr') for k,v in parts.items()} for kind in MODELS[:2]}
        for seed in cfg['seeds']:
            for name in MODELS:
                key=f'{scenario}_{name}_{seed}'
                rowpath=root/'tables'/f'{key}.json'
                if rowpath.exists():
                    rows.append(json.loads(rowpath.read_text()))
                    print('Resume: '+key,flush=True)
                    continue
                print('Training '+key,flush=True)
                if name.endswith('_lr'):
                    f=cache[name]
                    model,seconds,selection=fit_baseline(f['train'],y['train'],f['validation'],y['validation'],seed)
                    vp=model.predict_proba(f['validation'])[:,1]
                    tp=model.predict_proba(f['test'])[:,1]
                    joblib.dump(model,root/'checkpoints'/f'{key}.joblib')
                    parameters=int(model[-1].coef_.size+model[-1].intercept_.size)
                else:
                    model,history,seconds,selection=fit_transformer(datasets['train'],datasets['validation'],cfg,seed,name=='time_transformer')
                    vp=predict(model,datasets['validation'],cfg['device'])
                    tp=predict(model,datasets['test'],cfg['device'])
                    dump_json(root/'histories'/f'{key}.json',history)
                    torch.save(dict(state_dict={k:v.cpu() for k,v in model.state_dict().items()},config=cfg,
                                    use_time=name=='time_transformer',seed=seed,scenario=scenario),root/'checkpoints'/f'{key}.pt')
                    parameters=sum(p.numel() for p in model.parameters())
                threshold=choose_threshold(y['validation'],vp)
                row=dict(scenario=scenario,model=name,seed=seed,seconds=seconds,parameters=parameters,
                         validation_selection=selection,prevalence=float(y['test'].mean()),**metrics(y['test'],tp,threshold))
                pd.DataFrame(dict(patient_id=[r['patient_id'] for r in parts['test']],label=y['test'],probability=tp)).to_csv(root/'predictions'/f'{key}.csv',index=False)
                dump_json(rowpath,row)
                rows.append(row)
                pd.DataFrame(rows).to_csv(root/'tables'/'runs.csv',index=False)
                print(f"  AUROC={row['auroc']:.3f} AUPRC={row['auprc']:.3f} seconds={seconds:.1f}",flush=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(root/'tables'/'runs.csv',index=False)
    columns=['auroc','auprc','log_loss','brier','sensitivity','specificity','seconds']
    summary=frame.groupby(['scenario','model'])[columns].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary.reset_index().to_csv(root/'tables'/'comparison.csv',index=False)
    comparisons=[]
    for scenario in cfg['scenarios']:
        ensembles={}
        for model in MODELS:
            files=[pd.read_csv(root/'predictions'/f'{scenario}_{model}_{s}.csv') for s in cfg['seeds']]
            ensembles[model]=np.mean([f.probability.to_numpy() for f in files],axis=0)
        for other in ['order_transformer','temporal_lr']:
            comparisons.append(dict(scenario=scenario,comparison='time_transformer minus '+other,
                **paired_bootstrap(files[0].label.to_numpy(),ensembles['time_transformer'],ensembles[other],cfg['bootstrap_samples'])))
    pd.DataFrame(comparisons).to_csv(root/'tables'/'paired_bootstrap.csv',index=False)
    from .figures import make_figures
    make_figures(root,cfg)
    print('COMPLETE: '+str(root.resolve()),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/cpu.yaml')
    args=parser.parse_args()
    run(read_config(args.config))
