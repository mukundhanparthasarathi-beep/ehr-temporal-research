import copy
import numpy as np
import pytest
from src.generate_data import generate, validate_record, mechanism
from src.dataset import patient_split, encode, features

def test_reproducibility_and_future_exclusion():
    records=generate(150)
    assert records==generate(150)
    for r in records:
        validate_record(r)
        assert max(r['times'])<r['cutoff']<r['outcome_time']
        a,b=encode(r)
        mutated=dict(r,label=1-r['label'],outcome_time=999,oracle_probability=.123)
        c,d=encode(mutated)
        np.testing.assert_array_equal(a,c)
        np.testing.assert_array_equal(b,d)

def test_patient_separation():
    r=generate(100)
    s=patient_split(r)
    assert [len(s[k]) for k in s]==[70,15,15]
    assert len(set(np.concatenate(list(s.values()))))==100
    with pytest.raises(ValueError): patient_split(r+[r[0]])

def test_interventions_preserve_counts_and_flip_mechanism():
    r=generate(1)[0]
    edited=copy.deepcopy(r)
    i,j=[r['events'].index(c) for c in (1,2)]
    edited['events'][i],edited['events'][j]=edited['events'][j],edited['events'][i]
    np.testing.assert_array_equal(features([r]),features([edited]))
    assert mechanism(r['events'],r['times'],'order')!=mechanism(edited['events'],edited['times'],'order')
    assert mechanism(r['events'],r['times'],'frequency')==mechanism(edited['events'],edited['times'],'frequency')

def test_reject_leakage_and_bad_times():
    r=generate(1)[0]
    for bad in ([*r['times'][:-1],1.], [0.]*len(r['times'])):
        with pytest.raises(ValueError): encode(dict(r,times=bad))

def test_gap_rule_not_recoverable_from_token_counts_by_construction():
    r=generate(1)[0]
    k=max(r['events'].index(1),r['events'].index(2))
    for gap in (5.,50.):
        times=np.asarray(r['times']).copy()
        times[:k]-=gap-(times[k]-times[k-1])
        edited=dict(r,times=times.tolist())
        validate_record(edited)
        assert mechanism(r['events'],times,'gap')==(gap<14)
        np.testing.assert_array_equal(features([r]),features([edited]))
