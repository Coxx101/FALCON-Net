import csv,hashlib
from PIL import Image
from collections import Counter

def rows(name):
    with open(name+'.csv') as f: return list(csv.DictReader(f))
data=rows('manifest')
assert len(data)==len(set(r['pixel_sha256'] for r in data))==2000
for r in data:
    assert hashlib.sha256(Image.open(r['path']).convert('RGB').tobytes()).hexdigest()==r['pixel_sha256']
print(Counter((r['split'],r['label']) for r in data))
pred=rows('predictions')
assert len(pred)==1200
for i,m in enumerate(rows('metrics')):
    group=pred[i*200:i*200+200]
    assert [(r['file'],r['truth']) for r in group]==[(r['path'],r['label']) for r in data if r['split']=='test']
    ok=[r['truth']==r['prediction'] for r in group]
    assert sum(ok)/200==float(m['accuracy'])
    if not i: base=ok
    print(m['model'],m['quality'],sum(ok),'lost',sum(a and not b for a,b in zip(base,ok)),'gained',sum(b and not a for a,b in zip(base,ok)))
