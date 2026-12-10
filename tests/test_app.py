from pathlib import Path
import pytest
from app import app,RESULTS

def test_home_and_health():
    client=app.test_client()
    assert client.get('/').status_code==200
    assert client.get('/api/health').json['mode']=='synthetic research'

def test_reject_invalid_patient_input():
    client=app.test_client()
    assert client.post('/api/predict',json={'scenario':'real_patient'}).status_code==400
    assert client.post('/api/predict',json={'patient':-1}).status_code==400
    assert client.post('/api/predict',json={'gap':-1}).status_code==400

@pytest.mark.skipif(not (RESULTS/'tables/comparison.csv').exists(),reason='Requires completed fitted artifacts')
def test_live_inference_uses_saved_models_and_preserves_invariants():
    client=app.test_client()
    response=client.post('/api/predict',json={'scenario':'gap','patient':2,'gap':50})
    assert response.status_code==200
    r=response.json
    assert sorted(r['original']['events'])==sorted(r['edited']['events'])
    assert len(r['predictions'])==4
    for p in r['predictions']:
        assert 0<=p['edited']<=1
        if p['model'] in ('counts_lr','order_transformer'):
            assert abs(p['edited']-p['original'])<1e-6
