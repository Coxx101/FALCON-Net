"""Frozen-weight model transfer study. No retraining or threshold tuning."""
import csv,hashlib,io,os,sys
from pathlib import Path
from PIL import Image
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
sys.path.insert(0,str(P))
from run import load,tensor

def read(p):
    with p.open() as f: return list(csv.DictReader(f))
def jpeg(im,q):
    stream=io.BytesIO()
    im.save(stream,'JPEG',quality=q,subsampling=2)
    return Image.open(stream).convert('RGB')

def cases():
    seen=set()
    for r in read(P/'jpeg/inputs.csv'):
        yield 'SDXL' if r['label']=='1' else 'Real',r['source'],P/'jpeg'/r['path'],r['rgb_sha256']
        seen.add(r['rgb_sha256'])
    for r in read(ROOT/'manifest.csv'):
        assert r['crop_sha256'] not in seen
        seen.add(r['crop_sha256'])
        yield r['model'],r['file'],ROOT/'data'/r['model']/Path(r['file']).name,r['crop_sha256']

@torch.inference_mode()
def run():
    os.chdir(P/'highres/160')
    for line in (P/'jpeg/weights.sha256').read_text().splitlines():
        key,path=line.split()
        assert hashlib.sha256((P/path).read_bytes()).hexdigest()==key
    items=list(cases())
    assert len(items)==300
    images=[]
    for group,name,path,digest in items:
        im=Image.open(path).convert('RGB')
        assert im.size==(160,160) and hashlib.sha256(im.tobytes()).hexdigest()==digest
        images.append(im)
    base=[jpeg(x,90) for x in images]
    with (ROOT/'scores.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['detector','encoding','source','file','truth','score','prediction'])
        for mode in ('both','inp','lvp'):
            net=load(mode).to(memory_format=torch.channels_last)
            previous={(int(r['q1']),int(r['q2']),r['source']):int(r['prediction']) for r in read(P/'jpeg'/(mode+'_scores.csv'))}
            for enc,ims,a,b in [('Q90',base,90,0),('Q90-Q50',[jpeg(x,50) for x in base],90,50),('no-extra',images,0,0)]:
                x=tensor([np.asarray(im) for im in ims]).to(memory_format=torch.channels_last)
                probs=torch.cat([net(batch).flatten().sigmoid() for batch in x.split(8)]).numpy()
                assert np.isfinite(probs).all()
                for (group,name,_,_),prob in zip(items,probs,strict=True):
                    pred=int(prob>=.5)
                    if group in ('SDXL','Real'):assert previous[a,b,name]==pred
                    w.writerow([mode,enc,group,name,int(group!='Real'),float(prob),pred])
                f.flush()
                print(mode,enc,'positive counts',[(g,sum(p>=.5 for t,p in zip(items,probs) if t[0]==g)) for g in dict.fromkeys(t[0] for t in items)],flush=True)
if __name__=='__main__':run()
