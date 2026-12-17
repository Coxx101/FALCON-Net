"""Use frozen models only. The ROC comparison is descriptive, not a deployed threshold."""
from lock import *
from sklearn.metrics import average_precision_score
from scipy.stats import binomtest
from collections import Counter

def write(name,items):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
def get_params(name):
    return {} if name=='v4' else dict(np.load(ROOT/(name+'.npz')))
def evaluate():
    d=dict(np.load(ROOT/'inputs.npz'))
    locked=json.loads((ROOT/'locked.json').read_text())
    idx=split=='test'
    y=label[idx]
    group=source[idx]
    assert (sum(y),sum(1-y))==(200,160)
    assert len(set(r['sha256'] for r in rows))==len(rows)
    assert len(set(r['prompt'] for r in csv.DictReader((ROOT/'holdout.csv').open())))==51
    stats=[];preds=[];changes=[]
    for stress in [False,True]:
        cond='recompressed' if stress else 'original'
        for name,config in locked.items():
            params=get_params(name)
            weight=config['weight']
            threshold=config['threshold']
            assert sum(predict(d,split=='cal',params,weight)>=threshold)==6
            p=predict(d,idx,params,weight,stress)
            assert np.isfinite(p).all()
            if name=='v4': ref=p
            preds.extend(dict(condition=cond,model=name,source=r['source'],file=r['name'],truth=r['label'],score=v,prediction=int(v>=threshold)) for r,v in zip([r for r in rows if r['split']=='test'],p,strict=True))
            for rule,cut in [('cal',threshold),('roc10',np.sort(p[y==0])[-17].astype(float)/2+np.sort(p[y==0])[-16].astype(float)/2),('default',0.)]:
                if rule=='default' and name!='v4':continue
                z=p>=cut
                if rule=='roc10': assert sum(z[y==0])==16
                if name=='v4':
                    if rule=='cal':refs={}
                    refs[rule]=z
                for s in ['all','Unsplash','DIV2K','FLUX.1-dev','FLUX.2-dev','Qwen-Image','Nano Banana Pro']:
                    take=np.ones(len(y),bool) if s=='all' else (group==s)
                    real=(y==0)&take;fake=(y==1)&take
                    both=(take|(y==0)) if fake.any() else (take|(y==1))
                    tp=int(sum(z & fake));fp=int(sum(z & real))
                    stats.append(dict(condition=cond,model=name,rule=rule,source=s,
                        positive=tp+fp,total=int(take.sum()),tp=tp,fp=fp,
                        recall=tp/sum(fake) if fake.any() else '',fpr=fp/sum(real) if real.any() else '',
                        auc=roc_auc_score(y[both],p[both]),ap=average_precision_score(y[both],p[both])))
                if name!='v4':
                    for t in (0,1):
                        base=(refs[rule][y==t]==t)
                        new=(z[y==t]==t)
                        a,b=sum(new&~base),sum(~new&base)
                        changes.append(dict(condition=cond,model=name,rule=rule,label=t,gained=a,lost=b))
    write('summary.csv',stats)
    write('scores.csv',preds)
    write('changes.csv',changes)
    for r in stats:
        if r['source']=='all':
            print(r['condition'],r['model'],r['rule'],r['tp'],r['fp'],round(r['auc'],3))
if __name__=='__main__':evaluate()
