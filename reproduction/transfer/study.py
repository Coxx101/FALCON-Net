"""Development comparison uses old validation examples only; no held-out outcomes."""
from compare import *
from sklearn.metrics import roc_auc_score
def training(name):
    if name=='sdxl': return train_mask(False)
    if name=='mixed':return train_mask(True)
    if name=='all4':return train_mask(True)|((split=='dev')&np.isin(source,UNSEEN))
    raise ValueError(name)

def learn(d,name,kind='both',method='linear'):
    mask=training(name)
    indices=np.flatnonzero(mask)
    assert not np.isin(split[indices],['test','cal','val']).any()
    blocks=['native','jpeg'] if kind=='both' else [kind]
    x=np.vstack([d[k][mask] for k in blocks])
    return fit(x,np.ones(len(x),dtype=bool),method,np.tile(label[mask],len(blocks)))

def scores(x,base,params,w):
    return apply(x,params)+w*base.clip(-6,6)

def evaluate_dev(d):
    results=[]
    for train in ['sdxl','mixed']:
        for kind in ['native','jpeg','both']:
            for method in ['linear','rbf']:
                params=learn(d,train,kind,method)
                for w in (0,.1,.25,.5):
                    record=dict(train=train,features=kind,method=method,weight=w)
                    for k,base in [('native','base'),('jpeg','stress')]:
                        p=scores(d[k][DEV],d[base][DEV],params,w)
                        y=label[DEV]
                        record[k+'_auc']=roc_auc_score(y,p)
                        record[k+'_recall_at10']=(p[y==1]>np.sort(p[y==0])[-6]).mean()
                    record['mean_auc']=(record['native_auc']+record['jpeg_auc'])/2
                    results.append(record)
    return results
if __name__=='__main__':
    work=Path(sys.argv[1])
    d=table(work)
    for key in ['jpeg','stress']:d[key]=np.load(work/(key+'.npy'))
    results=evaluate_dev(d)
    with open(ROOT/'development.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    for train in ['sdxl','mixed']:
        for r in sorted([r for r in results if r['train']==train],key=lambda r:-r['mean_auc'])[:8]:
            print(*[round(v,4) if isinstance(v,float) else v for v in r.values()])
