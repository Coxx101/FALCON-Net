import csv
from pathlib import Path
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score,average_precision_score
from itertools import combinations,product
from collections import Counter

root=Path(__file__).resolve().parent
def read(name):
    with (root/name).open() as f:return list(csv.DictReader(f))
def write(name,rows):
    with (root/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def validate(group):
    assert len(group)==50
    for r in group:
        assert int(r['prediction'])==int(float(r['score'])>=.5)
    return {r['file']:int(r['prediction']) for r in group}

allrows=read('scores.csv')
assert len(allrows)==2700
sources=['SDXL','FLUX.1-dev','FLUX.2-dev','Qwen-Image','Nano Banana Pro']
meta=read('manifest.csv')
assert len(set(r['sha256'] for r in meta))==len(set(r['crop_sha256'] for r in meta))==200
prompts=[{r['file']:r['prompt'] for r in meta if r['model']==name} for name in sources[1:4]]
assert len(prompts[0])==len(set(prompts[0].values()))==50 and prompts[0]==prompts[1]==prompts[2]
summary=[]
paired=[]
for mode,enc in product(['both','inp','lvp'],['Q90','Q90-Q50','no-extra']):
    data=[r for r in allrows if (r['detector'],r['encoding'])==(mode,enc)]
    real=[r for r in data if r['source']=='Real']
    fp=sum(validate(real).values())
    cases={}
    for source in sources:
        fake=[r for r in data if r['source']==source]
        cases[source]=validate(fake)
        assert len(cases[source])==50
        if source!='SDXL': assert set(cases[source])=={r['file'] for r in meta if r['model']==source}
        tp=sum(cases[source].values())
        lo,hi=binomtest(tp,50).proportion_ci(method='wilson')
        y=[0]*50+[1]*50
        p=[float(r['score']) for r in real+fake]
        summary.append(dict(detector=mode,encoding=enc,source=source,tp=tp,fn=50-tp,fp=fp,tn=50-fp,
                            recall=tp/50,low=lo,high=hi,fpr=fp/50,accuracy=(50-fp+tp)/100,
                            auc=roc_auc_score(y,p),ap=average_precision_score(y,p)))
    for a,b in combinations(sources[1:4],2):
        w=sum(cases[a][k]>cases[b][k] for k in prompts[0])
        l=sum(cases[a][k]<cases[b][k] for k in prompts[0])
        paired.append(dict(detector=mode,encoding=enc,model_a=a,model_b=b,only_a=w,only_b=l,
                           p=binomtest(w,w+l).pvalue if w+l else 1))
write('summary.csv',summary)
write('paired.csv',paired)
full=read('full_scores.csv')
assert len(full)==200
views=[]
for source in sources[1:]:
    full_set=validate([r for r in full if r['source']==source])
    crop=validate([r for r in allrows if (r['source'],r['detector'],r['encoding'])==(source,'both','Q90')])
    assert set(crop)==set(full_set)
    views.append(dict(source=source,crop=sum(crop.values()),full=sum(full_set.values()),
                      crop_only=sum(crop[k]>full_set[k] for k in crop),full_only=sum(crop[k]<full_set[k] for k in crop)))
write('views.csv',views)
