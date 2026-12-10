import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve

COLORS=['#8a98a5','#d89c39','#5c6ad0','#008f83']
LABELS=['Counts LR','Temporal LR','Order transformer','Time transformer']

def make_figures(root,cfg):
    from .experiments import MODELS
    root=Path(root)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
    summary=pd.read_csv(root/'tables/comparison.csv')
    fig,axs=plt.subplots(1,len(cfg['scenarios']),figsize=(15,4),sharey=True)
    for ax,scenario in zip(np.atleast_1d(axs),cfg['scenarios']):
        sub=summary[summary.scenario==scenario].set_index('model').loc[MODELS]
        ax.bar(np.arange(4),sub.auroc_mean,yerr=sub.auroc_std,color=COLORS,capsize=3)
        ax.set(title=scenario.capitalize(),ylim=(0,1),xticks=np.arange(4),xticklabels=['Count','Temporal','Order','Time'])
        ax.axhline(.5,c='gray',ls='--',lw=.7)
    np.atleast_1d(axs)[0].set_ylabel('Held-out AUROC (mean +/- seed SD)')
    fig.suptitle('Synthetic mechanism benchmark | fixed cohort, three optimization seeds')
    fig.tight_layout();fig.savefig(root/'figures/comparison.png');plt.close(fig)
    for scenario in cfg['scenarios']:
        fig,axs=plt.subplots(1,3,figsize=(13,3.8))
        for model,label,color in zip(MODELS,LABELS,COLORS):
            # Seed 17 diagnostic curves are descriptive, never used for model selection.
            p=pd.read_csv(root/'predictions'/f'{scenario}_{model}_{cfg["seeds"][0]}.csv')
            fpr,tpr,_=roc_curve(p.label,p.probability)
            precision,recall,_=precision_recall_curve(p.label,p.probability)
            observed,predicted=calibration_curve(p.label,p.probability,n_bins=8,strategy='quantile')
            axs[0].plot(fpr,tpr,color=color,label=label)
            axs[1].plot(recall,precision,color=color)
            axs[2].plot(predicted,observed,'o-',color=color,ms=3)
        axs[0].plot([0,1],[0,1],'--',color='gray',lw=.7)
        axs[2].plot([0,1],[0,1],'--',color='gray',lw=.7)
        axs[1].axhline(p.label.mean(),color='gray',ls='--',lw=.7)
        for ax in axs: ax.set(xlim=(0,1),ylim=(0,1))
        axs[0].set(title='ROC',xlabel='False positive rate',ylabel='Sensitivity')
        axs[1].set(title='Precision-recall',xlabel='Recall',ylabel='Precision')
        axs[2].set(title='Calibration',xlabel='Predicted probability',ylabel='Observed fraction')
        axs[0].legend(fontsize=8,loc='lower right')
        fig.suptitle(f'{scenario.capitalize()} | synthetic test set | seed {cfg["seeds"][0]}')
        fig.tight_layout();fig.savefig(root/'figures'/f'{scenario}_diagnostics.png');plt.close(fig)
    fig,axs=plt.subplots(1,len(cfg['scenarios']),figsize=(15,3.8),sharey=True)
    for ax,scenario in zip(np.atleast_1d(axs),cfg['scenarios']):
        for model,color in zip(MODELS[2:],COLORS[2:]):
            h=pd.read_json(root/'histories'/f'{scenario}_{model}_{cfg["seeds"][0]}.json')
            ax.plot(h.epoch,h.train_loss,color=color,ls='--',label=model.replace('_transformer','')+' train')
            ax.plot(h.epoch,h.validation_loss,color=color,label=model.replace('_transformer','')+' validation')
        ax.set(title=scenario.capitalize(),xlabel='Epoch')
    np.atleast_1d(axs)[0].set_ylabel('Binary cross entropy')
    np.atleast_1d(axs)[-1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(root/'figures/training.png');plt.close(fig)
