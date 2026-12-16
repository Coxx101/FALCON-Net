"""Aggregate changes by image first. A JPEG variant is not a new sample."""
import numpy as np
from analysis import collect, MODES, FIRST, SECOND, write, read

def sensitivity(y,scores):
    rng=np.random.default_rng(42)
    resamples=np.hstack([rng.choice(np.flatnonzero(y==label), (5000,50)) for label in (0,1)])
    def summarize(x):
        lo,hi=np.quantile(x[resamples].mean(axis=1),[.025,.975])
        return x.mean(),lo,hi
    results=[]
    for a in FIRST:
        values={}
        for mode in MODES:
            original=scores[mode,a,0]
            p=np.stack([scores[mode,a,b] for b in SECOND[1:]])
            values[mode]={
                'flip':((p>=.5)!=(original>=.5)).mean(axis=0),
                'abs_score_change':np.abs(p-original).mean(axis=0),
                'accuracy_change':((p>=.5)==y).mean(axis=0)-((original>=.5)==y)}
        values['inp_minus_lvp']={key:v-values['lvp'][key] for key,v in values['inp'].items()}
        for mode,metrics in values.items():
            for metric,v in metrics.items():
                mean,lo,hi=summarize(v)
                results.append(dict(q1=a,mode=mode,metric=metric,mean=mean,lower=lo,upper=hi))
    write('sensitivity.csv',results)

def historical_errors():
    # Retain the actual baseline used for each earlier experiment.
    results=[]
    for dataset,filename,size in [('cifake','../predictions.csv',None),
                                  ('hr32','../highres/predictions.csv','32'),
                                  ('hr160','../highres/predictions.csv','160')]:
        table=read(filename)
        if size:
            rows=[r for r in table if r['test_px']==size]
        else:
            rows=[r for r in table if r['model']=='both']
        for quality in (('base' if size else 'original'),'95','75','50'):
            subset=[r for r in rows if r['quality']==quality]
            counts=[sum(r['truth']==str(label) for r in subset) for label in (0,1)]
            assert counts==([50,50] if size else [100,100])
            fp,fn=[sum(r['truth']==str(label) and r['prediction']!=str(label) for r in subset) for label in (0,1)]
            results.append(dict(dataset=dataset,quality=quality,n_real=counts[0],n_ai=counts[1],
                                fp=fp,fn=fn,fpr=fp/counts[0],fnr=fn/counts[1],acc=1-(fp+fn)/sum(counts)))
    write('historical_errors.csv',results)

if __name__=='__main__':
    historical_errors()
    sensitivity(*collect())
