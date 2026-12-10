import copy
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss
from .models import build_model
from .utils import seed_all

def predict(model,dataset,device='cpu',batch_size=256):
    model.eval()
    outputs=[]
    with torch.inference_mode():
        for codes,times,_ in DataLoader(dataset,batch_size=batch_size):
            outputs.append(torch.sigmoid(model(codes.to(device),times.to(device))).cpu().numpy())
    return np.concatenate(outputs)

def fit_transformer(train,validation,cfg,seed,use_time):
    seed_all(seed)
    device=cfg['device']
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable. Use configs/cpu.yaml.')
    model=build_model(cfg,use_time).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    loader=DataLoader(train,batch_size=cfg['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(seed))
    loss_fn=torch.nn.BCEWithLogitsLoss()
    best,best_state,best_epoch=float('inf'),None,None
    history=[]
    started=time.perf_counter()
    for epoch in range(cfg['epochs']):
        model.train()
        running=0.
        for codes,times,y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(codes.to(device),times.to(device)),y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            running+=loss.item()*len(y)
        vp=predict(model,validation,device)
        vl=log_loss(validation.labels.numpy(),vp,labels=[0,1])
        history.append(dict(epoch=epoch+1,train_loss=running/len(train),validation_loss=float(vl)))
        if vl<best:
            best,best_state,best_epoch=vl,copy.deepcopy(model.state_dict()),epoch+1
        print(f'  epoch={epoch+1} train={running/len(train):.4f} validation={vl:.4f}',flush=True)
    model.load_state_dict(best_state)
    return model,history,time.perf_counter()-started,best_epoch

def fit_baseline(x,y,vx,vy,seed):
    started=time.perf_counter()
    best_model,best_loss,best_c=None,float('inf'),None
    for c in (.01,.1,1.,10.):
        model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000,random_state=seed))
        model.fit(x,y)
        loss=log_loss(vy,model.predict_proba(vx)[:,1],labels=[0,1])
        if loss<best_loss:
            best_model,best_loss,best_c=model,loss,c
    return best_model,time.perf_counter()-started,best_c
