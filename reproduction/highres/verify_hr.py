from pathlib import Path
import csv,hashlib
from collections import Counter
from PIL import Image
from scipy.stats import binomtest

def table(path):
    with open(path) as f: return list(csv.DictReader(f))

rows=table('160/manifest.csv')
assert rows==table('32/manifest.csv') and len(rows)==len({r['source'] for r in rows})==450
for split,n in [('train',30),('val',5),('test',10)]:
    counts=Counter((r['label'],r['source'].split('/')[1]) for r in rows if r['split']==split)
    assert len(counts)==10 and set(counts.values())=={n}
for size in [32,160,512]:
    seen=set()
    for r in rows:
        if size==512 and r['split']!='test': continue
        im=Image.open(Path(str(size),r['path']))
        assert im.size==(size,size)
        key=hashlib.sha256(im.tobytes()).digest()
        assert key not in seen
        seen.add(key)
test=[(r['source'],r['label']) for r in rows if r['split']=='test']
pred=table('predictions.csv')
metrics=table('metrics.csv')
assert len(pred)==900 and len(metrics)==9
ok=[]
for i,m in enumerate(metrics):
    group=pred[100*i:100*i+100]
    assert [(r['source'],r['truth']) for r in group]==test
    for r in group:
        assert all(r[k]==m[k] for k in ('train_px','test_px','quality'))
        assert int(r['prediction'])==int(float(r['fake_score'])>=.5)
    hits=[r['truth']==r['prediction'] for r in group]
    assert sum(hits)/100==float(m['accuracy'])
    ok.append(hits)
for a,b in [(0,4),(4,5),(4,6),(4,7),(4,8)]:
    gains=sum(not x and y for x,y in zip(ok[a],ok[b]))
    losses=sum(x and not y for x,y in zip(ok[a],ok[b]))
    print(a,b,'gain',gains,'loss',losses,'paired p',binomtest(gains,gains+losses).pvalue if gains+losses else 1)
