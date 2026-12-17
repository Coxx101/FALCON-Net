"""Select candidates on development rows only; never score final holdout here."""
from pathlib import Path
import sys,csv,json,os
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from features import ROOT,read

rows=read()
split=np.array([r['split'] for r in rows])
source=np.array([r['source'] for r in rows])
label=np.array([int(r['label']) for r in rows])
ADDED=['FLUX.1-dev','Qwen-Image']
UNSEEN=['FLUX.2-dev','Nano Banana Pro']
DEV=(split=='dev') & np.isin(source,UNSEEN+['Unsplash'])
def train_mask(mix):
    return (split=='train') | ((split=='extra') | ((split=='dev') & np.isin(source,ADDED)) if mix else False)

def apply(f,params):
    x=np.clip((f-params['mu'])/params['sd'],-4,4)
    if 'sv' in params:
        d2=(x**2).sum(1)[:,None]+params['ss'][None,:]-2*x@params['sv'].T
        x=np.exp(-params['gamma']*d2.clip(0))
    return x@params['coef']+params['bias']

def fit(x,t,method,labels=label):
    a=x[t].astype(float)
    params=dict(mu=a.mean(0),sd=a.std(0).clip(1e-6))
    z=np.clip((a-params['mu'])/params['sd'],-4,4)
    if method=='linear':
        model=LogisticRegression(C=.03,class_weight='balanced',max_iter=500).fit(z,labels[t])
        params.update(coef=model.coef_[0],bias=model.intercept_[0])
    else:
        model=SVC(C=3,class_weight='balanced').fit(z,labels[t])
        sv=model.support_vectors_
        params.update(coef=model.dual_coef_[0],bias=model.intercept_[0],sv=sv,ss=(sv**2).sum(1),gamma=model._gamma)
    assert np.allclose(model.decision_function(z),apply(a,params),atol=1e-6)
    return params

def table(work):
    d={k:np.load(work/(k+'.npy')) for k in ['cnn','native','small'] if (work/(k+'.npy')).exists()}
    if 'cnn' in d:
        d['base']=d['cnn'][:,0]
        d['cnn']=d['cnn'][:,1:]
    return d

def stack(d,key):
    return np.column_stack([d[name] for name in key.split('+')])
def dev(work):
    d=table(work)
    result=[]
    def record(name,score):
        y=label[DEV]
        neg=score[y==0]
        auc=roc_auc_score(y,score)
        group_aucs=[]
        for s in UNSEEN:
            take=(source[DEV]==s)|(y==0)
            group_aucs.append(roc_auc_score(y[take],score[take]))
        cut=np.sort(neg)[-6]
        recall=(score[y==1]>cut).mean()
        result.append(dict(model=name,auc=auc,flux2=group_aucs[0],banana=group_aucs[1],recall_at_10pct=recall))
    if 'base' in d:record('v4',d['base'][DEV])
    for key in ('cnn','small','small+cnn','native','native+cnn','native+small','native+small+cnn'):
        if not set(key.split('+')).issubset(d):continue
        x=stack(d,key)
        for mix in (False,True):
            for method in ['linear','rbf']:
                train=train_mask(mix)
                assert not (DEV & train).any() and not ((split=='test') & train).any()
                params=fit(x,train,method)
                record(('-mixed' if mix else '-sdxl').join([key,'-'])+method,apply(x[DEV],params))
    for r in result:print(r['model'],*(round(float(x),3) for x in list(r.values())[1:]))
    with (work/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
if __name__=='__main__':dev(Path(sys.argv[1]))
