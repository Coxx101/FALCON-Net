"""Additional, non-development generator and photos. Never refit or adjust thresholds."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import random,sys,csv,hashlib,io,time,json
from urllib.request import urlopen
from PIL import Image,ImageOps
import numpy as np
from features import ROOT
work=Path(sys.argv[1]);out=work/'external'
out.mkdir(exist_ok=True)
def get(url):
    for trial in range(4):
        try:
            with urlopen(url,timeout=50) as f:return f.read()
        except Exception:
            if trial==3:raise
            time.sleep(2**trial)

def fetch(r):
    file=out/r['name']
    raw=file.read_bytes() if file.exists() else get(r['url'])
    im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB')
    assert min(im.size)>=512
    file.write_bytes(raw)
    x,y=(im.width-512)//2,(im.height-512)//2
    img=np.asarray(im.crop((x,y,x+512,y+512)))
    h=hashlib.sha256(img.tobytes()).hexdigest()
    if 'sha256' in r:assert h==r['sha256']
    r.update(sha256=h,width=im.width,height=im.height)
    np.save(work/'crops'/(h+'.npy'),img)
    return r

if __name__=='__main__':
    file=ROOT/'external.csv'
    if file.exists():
        with file.open() as f:cases=list(csv.DictReader(f))
    else:
        repo='ash12321/seedream-4.5-generated-2k'
        rev=json.loads(get('https://huggingface.co/api/datasets/'+repo))['sha']
        cases=[dict(source='Kodak',name=f'kodim{i:02}.png',url=f'https://r0k.us/graphics/kodak/kodak/kodim{i:02}.png') for i in range(1,25)]
        cases.extend(dict(source='Seedream 4.5',name=f'image_{i:04}.png',url=f'https://huggingface.co/datasets/{repo}/resolve/{rev}/image_{i:04}.png') for i in random.Random(773).sample(range(1,201),50))
    with ThreadPoolExecutor(5) as pool:
        for i,r in enumerate(pool.map(fetch,cases)):
            if i%10==9: print(i+1,flush=True)
    with file.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(cases[0]))
        w.writeheader();w.writerows(cases)
