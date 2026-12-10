"""Local synthetic research explorer. No uploads, cloud services, or clinical inference."""
import json
from pathlib import Path
import pandas as pd
import torch
from flask import Flask, jsonify, request, send_from_directory
from src.generate_data import mechanism
from src.inference import predict_records,intervene
from src.experiments import MODELS

ROOT=Path(__file__).parent.resolve()
RESULTS=ROOT/'results'
app=Flask(__name__,static_folder='web',static_url_path='/static')
app.config['MAX_CONTENT_LENGTH']=16384
torch.set_num_threads(2)

@app.get('/')
def index(): return send_from_directory(ROOT/'web','index.html')

@app.get('/api/health')
def health(): return jsonify(status='ok',mode='synthetic research',ready=(RESULTS/'tables/comparison.csv').exists())

@app.get('/api/results')
def results():
    path=RESULTS/'tables/comparison.csv'
    if not path.exists(): return jsonify(error='Training has not finished.'),503
    return jsonify(summary=pd.read_csv(path).to_dict('records'),manifest=json.loads((RESULTS/'manifest.json').read_text()))

@app.get('/figures/<name>')
def figure(name): return send_from_directory(RESULTS/'figures',name)

@app.post('/api/predict')
def patient():
    try:
        data=request.get_json()
        scenario=data.get('scenario','gap')
        if scenario not in ('frequency','order','gap'): raise ValueError('Unknown scenario.')
        index=int(data.get('patient',0))
        if not 0<=index<200: raise ValueError('Patient must be between 0 and 199.')
        gap=data.get('gap')
        if gap is not None and not 1<=float(gap)<=90: raise ValueError('Gap must be 1-90 days.')
        records=json.loads((RESULTS/'data'/f'{scenario}.json').read_text())
        ids=set(json.loads((RESULTS/'data'/f'{scenario}_split.json').read_text())['test'])
        original=[r for r in records if r['patient_id'] in ids][index]
        edited=intervene(original,bool(data.get('swap',False)),gap)
        predictions=[]
        cfg=json.loads((RESULTS/'manifest.json').read_text())['config']
        for model in MODELS:
            p,sd=predict_records(RESULTS,scenario,model,[original,edited],cfg['seeds'])
            predictions.append(dict(model=model,original=float(p[0]),edited=float(p[1]),seed_sd=float(sd[1])))
        def oracle(r): return cfg['positive_probability'] if mechanism(r['events'],r['times'],scenario) else cfg['noise']
        return jsonify(original=original,edited=edited,predictions=predictions,oracle_original=oracle(original),oracle_edited=oracle(edited))
    except (ValueError,TypeError,IndexError) as exc: return jsonify(error=str(exc)),400
    except FileNotFoundError: return jsonify(error='Complete training before opening the patient explorer.'),503

if __name__=='__main__': app.run(host='127.0.0.1',port=8765,debug=False)
