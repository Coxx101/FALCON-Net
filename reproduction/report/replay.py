"""Recalculate all V5 fixed rules and exploratory tests using the saved arrays.
Run python replay.py [reproduction_directory] inside the extracted evidence folder."""
import sys,csv,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix
from scipy.stats import binomtest
from collections import Counter
folder=Path(__file__).resolve().parent
root=(Path(sys.argv[1]) if len(sys.argv)>1 else folder.parent)/'transfer'
sys.path.insert(0,str(root))
from study import training,fit,apply,split,label,rows
def read(name):
    return list(csv.DictReader((root/name).open()))
def save(name,L):
    with (folder/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=L[0].keys())
        w.writeheader();w.writerows(L)
d=np.load(root/'inputs.npz')
cal=split=='cal'
train=training('all4')
assert (sum(cal),sum(train),sum(label[train]))==(60,530,350)
assert not np.any(train&(cal|(split=='test')))
sets={'main':([r for r in rows if r['split']=='test'],{k:d[k][split=='test'] for k in d})}
for name in ('external','confirm'):
    sets[name]=read(name+'.csv'),dict(np.load(root/(name+'_inputs.npz')))
assert len({r['sha256'] for r in rows+sets['external'][0]+sets['confirm'][0]})==1274
labels=['quantiles']*10+(['correlation']*44+['grid']*12+['spectrum']*32)*2
fields=np.array(labels*3)
assert len(fields)==558
summary=[];raw=[];cache={}
def calc(tag,name,params,w,mask=None,cut=None):
    if mask is None:mask=np.ones(558,dtype=bool)
    def run(x,z):
        if params is None:return z
        return apply(x[:,mask],params)+w*z.clip(-6,6)
    cs=run(d['native'][cal],d['base'][cal])
    if cut is None:cut=np.sort(cs)[-7:-5].mean()
    if name!='v4_default':assert sum(cs>=cut)==6
    for pool,(metadata,data) in sets.items():
        y=np.array([int(r['source'] not in ['Flickr2K','Kodak','Unsplash','DIV2K']) for r in metadata])
        for mode,x,z in [('original','native','base'),('recompressed','jpeg','stress')]:
            s=run(data[x],data[z]);pred=(s>=cut).astype(int)
            tn,fp,fn,tp=confusion_matrix(y,pred).ravel()
            auc=roc_auc_score(y,s);ap=average_precision_score(y,s)
            rec=dict(status=tag,pool=pool,condition=mode,model=name,dims=int(sum(mask)) if params is not None else 0,cut=cut,tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tn+tp)/len(y),precision=tp/(tp+fp) if tp+fp else '',recall=tp/(tp+fn),fpr=fp/(fp+tn),f1=2*tp/(2*tp+fp+fn),auc=auc,ap=ap)
            summary.append(rec);cache[(pool,mode,name)]=(y,s,pred)
            if tag=='archived':
                old=read(('' if pool=='main' else pool+'_')+'summary.csv')
                row=next(r for r in old if r['condition']==mode and r['model']==name.split('_default')[0] and r['rule']==('default' if name=='v4_default' else 'cal') and r.get('source','all')=='all')
                assert int(row['fp'])==fp and int(row['tp'])==tp and abs(float(row['auc'])-auc)<1e-10
            for r,v,t,b in zip(metadata,s,y,pred):
                raw.append(dict(pool=pool,condition=mode,model=name,source=r['source'],file=r['name'],truth=t,score=v,prediction=b))
calc('archived','v4_default',None,0,cut=0)
for k,v in json.loads((root/'locked.json').read_text()).items():
    calc('archived',k,None if k=='v4' else dict(np.load(root/(k+'.npz'))),v['weight'],cut=v['threshold'])
# post-hoc sensitivity checks. Only 530 originals fit the classifier.
a=np.load(root/'adapted.npz')
calc('exploratory','adapted_no_cnn',a,0)
for name in ['lr_replay','rbf_same','no_quantiles','no_correlation','no_grid','no_spectrum','no_aug']:
    keep=fields!=name.removeprefix('no_')
    versions=['native'] if name=='no_aug' else ['native','jpeg']
    x=np.vstack([d[k][train][:,keep] for k in versions])
    y=np.tile(label[train],len(versions))
    p=fit(x,np.ones(len(x),bool),'rbf' if name=='rbf_same' else 'linear',y)
    if name=='lr_replay':
        for key in a: np.testing.assert_allclose(p[key],a[key],atol=1e-6)
        continue
    calc('exploratory',name,p,.1,keep)
save('metrics_all.csv',summary);save('scores_all.csv',raw)
y,s,b=cache['confirm','original','v4_default']
_,ss,t=cache['confirm','recompressed','adapted']
pairs=[]
for group,mask in [('all',y>=0),('AI',y==1),('real',y==0)]:
    gain=int(((b!=y)&(t==y)&mask).sum());loss=int(((b==y)&(t!=y)&mask).sum())
    pairs.append(dict(group=group,gain=gain,loss=loss,both_correct=int(((b==y)&(t==y)&mask).sum()),both_wrong=int(((b!=y)&(t!=y)&mask).sum()),p=binomtest(gain,gain+loss).pvalue))
save('paired.csv',pairs)
ci=[]
for name,z in [('V4',b),('V5',t)]:
    for what,n,m in [('accuracy',sum(y==z),100),('tpr',sum((y==1)&(z==1)),50),('fpr',sum((y==0)&(z==1)),50)]:
        lo,hi=binomtest(n,m).proportion_ci(method='wilson')
        ci.append(dict(model=name,metric=what,n=n,total=m,low=lo,high=hi))
save('intervals.csv',ci)
print('Verified 36 archived rows and refitted all adapted LR coefficients.')
for r in summary:
    if r['pool']=='confirm' and r['condition']=='recompressed': print(r['model'],r['tp'],r['fp'], r['auc'])
print(pairs)
