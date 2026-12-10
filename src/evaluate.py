import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, brier_score_loss, roc_curve, confusion_matrix

def choose_threshold(y, p):
    fpr,tpr,threshold = roc_curve(y,p)
    good = np.isfinite(threshold)
    return float(threshold[good][np.argmax((tpr-fpr)[good])])

def metrics(y,p,threshold=.5):
    p = np.clip(p,1e-7,1-1e-7)
    tn,fp,fn,tp = confusion_matrix(y,p>=threshold,labels=[0,1]).ravel()
    return dict(auroc=float(roc_auc_score(y,p)),auprc=float(average_precision_score(y,p)),
                log_loss=float(log_loss(y,p,labels=[0,1])),brier=float(brier_score_loss(y,p)),
                sensitivity=float(tp/max(tp+fn,1)),specificity=float(tn/max(tn+fp,1)),threshold=float(threshold))

def paired_bootstrap(y,a,b,n=300,seed=11):
    rng=np.random.default_rng(seed)
    values=[]
    for _ in range(n):
        ix=rng.integers(0,len(y),len(y))
        if len(np.unique(y[ix]))==2:
            values.append(roc_auc_score(y[ix],a[ix])-roc_auc_score(y[ix],b[ix]))
    return dict(delta=float(roc_auc_score(y,a)-roc_auc_score(y,b)),
                low=float(np.quantile(values,.025)),high=float(np.quantile(values,.975)),
                scope='Patient bootstrap, seed-ensemble predictions on the fixed test cohort')
