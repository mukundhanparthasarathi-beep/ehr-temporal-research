import numpy as np
from src.evaluate import metrics,choose_threshold,paired_bootstrap
from src.generate_data import generate
from src.dataset import patient_split

def test_threshold_and_metrics_known_example():
    y=np.array([0,0,1,1]);p=np.array([.1,.2,.8,.9])
    threshold=choose_threshold(y,p)
    score=metrics(y,p,threshold)
    assert threshold==.8
    assert score['auroc']==score['auprc']==score['sensitivity']==score['specificity']==1.
    assert abs(score['brier']-.025)<1e-10

def test_paired_bootstrap_identical_predictions():
    y=np.array([0,1]*30);p=np.linspace(.1,.9,60)
    result=paired_bootstrap(y,p,p,n=30)
    assert result['delta']==result['low']==result['high']==0.

def test_label_permutation_preserves_split_prevalence():
    records=generate(1000)
    split=patient_split(records)
    rng=np.random.default_rng(1)
    for ids in split.values():
        labels=np.array([records[i]['label'] for i in ids])
        permuted=rng.permutation(labels)
        assert labels.sum()==permuted.sum()
        assert not np.array_equal(labels,permuted)
