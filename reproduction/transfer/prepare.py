"""Build deterministic disjoint pools. The work folder is never tracked by Git."""
import csv,random,io,sys,hashlib,zipfile
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from collections import Counter

ROOT=Path(__file__).resolve().parent
work=Path(sys.argv[1])
cache=work/'crops'
cache.mkdir(exist_ok=True)
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def digest(raw):return hashlib.sha256(raw).hexdigest()
def checked(name,key):
    with (work/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==key
    return zipfile.ZipFile(work/name)
hr=checked('hr.zip','02a1b0c36ee7c5423e36ed3eaf5706acba68ffc94ae6b3ba1982fc60cc4664af')
div=checked('div.zip','20dd31fd84d777bc1cf5d6b7654a3f569c0aec74458ae094122ad1d0489900fc')
rows=[]
hashes=[]
def add(raw,split,label,source,name,skip=False):
    im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB')
    if min(im.size)<512:
        assert skip
        return False
    x,y=(im.width-512)//2,(im.height-512)//2
    im=im.crop((x,y,x+512,y+512))
    a=np.asarray(im.convert('L').resize((9,8)))
    key=int.from_bytes(np.packbits(a[:,1:]>a[:,:-1]),'big')
    near=any((key^v).bit_count()<=5 for v in hashes)
    if skip and near:return False
    hashes.append(key)
    code=digest(im.tobytes())
    np.save(cache/(code+'.npy'),np.array(im))
    rows.append(dict(split=split,label=label,source=source,name=name,sha256=code,near=int(near)))
    return True
old=read(ROOT.parent/'highres/160/manifest.csv')
for r in old:
    add(hr.read(r['source']),dict(train='train',val='val',test='dev')[r['split']],int(r['label']),'SDXL' if r['label']=='1' else 'Unsplash',r['source'])
print('old complete',flush=True)
used={r['source'] for r in old}
rng=random.Random(2026)
for cat in ['animals','city','food','nature','people']:
    candidates=sorted(n for n in hr.namelist() if n.startswith('real_dataset/'+cat+'/') and n not in used)
    rng.shuffle(candidates)
    n=0
    for name in candidates:
        if add(hr.read(name),'cal' if n<10 else 'test',0,'Unsplash',name,True):n+=1
        if n==30:break
    assert n==30
names=sorted(n for n in div.namelist() if n.endswith('.png'))
random.Random(2026).shuffle(names)
for i,name in enumerate(names):
    add(div.read(name),'extra' if i<30 else 'cal' if i<40 else 'test',0,'DIV2K',name)
print('real complete',flush=True)
for f,d,split in [(ROOT.parent/'generators/manifest.csv','gen','dev'),(ROOT/'holdout.csv','new','test')]:
    for r in read(f):
        raw=(work/d/r['model']/Path(r['file']).name).read_bytes()
        assert digest(raw)==r['sha256']
        add(raw,split,1,r['model'],r['file'])
assert len({r['sha256'] for r in rows})==len(rows)==1100
with (ROOT/'samples.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(Counter((r['split'],r['source']) for r in rows))
print('near',[(r['split'],r['name']) for r in rows if r['near']])
