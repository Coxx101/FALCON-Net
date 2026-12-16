"""Compute class-specific and paired changes. Q=0 means skip that operation."""
import csv
from pathlib import Path
from collections import Counter
from itertools import product

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
MODES = ('both','inp','lvp')
FIRST = (0,75,90,95)
SECOND = (0,95,90,85,80,75,70,50)

def read(path):
    with (HERE/path).open() as f:
        return list(csv.DictReader(f))

def write(path, rows):
    with (HERE/path).open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def collect():
    inputs = read('inputs.csv')
    assert len(inputs)==len({r['source'] for r in inputs})==100
    assert Counter(r['label'] for r in inputs)=={'0':50,'1':50}
    y = np.array([int(r['label']) for r in inputs])
    scores = {}
    for mode in MODES:
        rows = read(mode+'_scores.csv')
        assert len(rows)==len(FIRST)*len(SECOND)*len(y)
        for a,b in product(FIRST,SECOND):
            chunk = [r for r in rows if (r['mode'],int(r['q1']),int(r['q2']))==(mode,a,b)]
            assert [(r['source'],r['truth']) for r in chunk]==[(r['source'],r['label']) for r in inputs]
            p = np.array([float(r['fake_score']) for r in chunk])
            assert ((p>=0)&(p<=1)).all()
            assert np.array_equal(p>=.5,[int(r['prediction']) for r in chunk])
            scores[mode,a,b] = p
        for a in FIRST:
            assert np.array_equal(scores[mode,a,0],scores[mode,0,a])
    previous=read('../highres/predictions.csv')
    assert sum(r['test_px']=='160' for r in previous)==400
    for r in previous:
        if r['test_px']!='160': continue
        i = next(i for i,x in enumerate(inputs) if x['source']==r['source'])
        p = scores['both',90,0 if r['quality']=='base' else int(r['quality'])][i]
        assert (p>=.5)==int(r['prediction']) and int(r['truth'])==y[i]
    return y,scores

def paired(win,loss):
    return binomtest(win,win+loss).pvalue if win+loss else 1.

def summarize():
    y,scores = collect()
    output = []
    flips = []
    for (mode,a,b),p in scores.items():
        original = scores[mode,a,0]
        right = (p>=.5)==y
        before = (original>=.5)==y
        gain = right & ~before
        loss = before & ~right
        fp = int(sum(~right & (y==0)))
        fn = int(sum(~right & (y==1)))
        record = dict(mode=mode,q1=a,q2=b,acc=right.mean(),tn=50-fp,fp=fp,fn=fn,tp=50-fn,
                      fpr=fp/50,fnr=fn/50,ap=average_precision_score(y,p),auc=roc_auc_score(y,p),
                      gain=sum(gain),loss=sum(loss),mcnemar_p=paired(sum(gain),sum(loss)),
                      flip_rate=(before!=right).mean(),mean_abs_change=abs(p-original).mean())
        for label,name in [(0,'real'),(1,'ai')]:
            mask = y==label
            w,l = sum(gain & mask),sum(loss & mask)
            record.update({name+'_gain':w,name+'_loss':l,name+'_p':paired(w,l),
                           name+'_mean_score':p[mask].mean()})
        output.append(record)
        if a==90 and b==50:
            for i,r in enumerate(read('inputs.csv')):
                if not (gain[i] or loss[i]): continue
                flips.append(dict(mode=mode,source=r['source'],truth=y[i],before=original[i],
                                  after=p[i],change='corrected' if gain[i] else 'new_error'))
    write('metrics.csv',output)
    write('flips_q90_q50.csv',flips)
    # Each row uses the same images. Do not treat JPEG variants as independent trials.
    contrasts=[]
    for a,b in product(FIRST,SECOND):
        orig = (scores['both',a,b]>=.5)==y
        for mode in ('inp','lvp'):
            other = (scores[mode,a,b]>=.5)==y
            w,l = sum(orig & ~other),sum(~orig & other)
            contrasts.append(dict(q1=a,q2=b,vs=mode,both_only=w,single_only=l,p=paired(w,l)))
    write('comparisons.csv',contrasts)
    # Compare each first encoding with Q90 at a fixed second-stage quality.
    histories=[]
    for mode,b in product(MODES,SECOND):
        ref=(scores[mode,90,b]>=.5)==y
        for a in (0,75,95):
            candidate=(scores[mode,a,b]>=.5)==y
            gains=candidate & ~ref
            losses=ref & ~candidate
            w,l=int(gains.sum()),int(losses.sum())
            histories.append(dict(mode=mode,q2=b,reference_q1=90,alternative_q1=a,
                                  gain=w,loss=l,acc_change_pp=w-l,
                                  real_change_pp=200*(candidate[y==0].sum()-ref[y==0].sum())/len(y),
                                  ai_change_pp=200*(candidate[y==1].sum()-ref[y==1].sum())/len(y),
                                  p=paired(w,l)))
    write('history_contrasts.csv',histories)
    print('Verified all 9,600 predictions, including 400 V2 decisions.')

if __name__=='__main__':
    summarize()
