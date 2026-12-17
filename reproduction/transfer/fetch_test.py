"""Use the revisions pinned in v4. Exclude previous filenames and prompts."""
import csv,hashlib,io,json,random,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from PIL import Image,ImageOps
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=Path(sys.argv[1]).resolve()
manifest=ROOT/'holdout.csv'
previous=list(csv.DictReader((ROOT.parent/'generators/manifest.csv').open()))
def get(url):
    for trial in range(5):
        try:
            with urlopen(url,timeout=40) as f:return f.read()
        except Exception:
            if trial==4:raise
            time.sleep(2**trial)
def select():
    rows=[]
    for model in dict.fromkeys(r['model'] for r in previous):
        old=[r for r in previous if r['model']==model]
        repo=old[0]['repo']
        rev=old[0]['revision']
        if model=='Nano Banana Pro':
            items={x['rfilename']:'' for x in json.loads(get(f'https://huggingface.co/api/datasets/{repo}/revision/{rev}'))['siblings'] if x['rfilename'].endswith('.png')}
        else:
            raw=get(f'https://huggingface.co/datasets/{repo}/resolve/{rev}/images/metadata.jsonl')
            items={'images/'+x['file_name']:x['prompt'] for x in map(json.loads,raw.splitlines())}
        remaining=sorted(set(items)-{x['file'] for x in old})
        for name in random.Random(2026).sample(remaining,50):
            assert not items[name] or items[name] not in {r['prompt'] for r in previous}
            rows.append(dict(model=model,repo=repo,revision=rev,file=name,prompt=items[name]))
    return rows
def fetch(r):
    path=OUT/r['model']/Path(r['file']).name
    path.parent.mkdir(parents=True,exist_ok=True)
    raw=path.read_bytes() if path.exists() else get('https://huggingface.co/datasets/{repo}/resolve/{revision}/{file}'.format(**r))
    h=hashlib.sha256(raw).hexdigest()
    if 'sha256' in r:assert r['sha256']==h
    im=Image.open(io.BytesIO(raw))
    assert im.size==(1024,1024)
    im.load()
    if 'A' in im.getbands():assert im.getchannel('A').getextrema()==(255,255)
    path.write_bytes(raw)
    r['sha256']=h
    return r
rows=list(csv.DictReader(manifest.open())) if manifest.exists() else select()
with ThreadPoolExecutor(6) as pool:
    for i,r in enumerate(pool.map(fetch,rows),1):
        if i%25==0:print(i,r['model'],flush=True)
assert len({r['sha256'] for r in previous+rows})==400
assert len(set(r['prompt'] for r in rows))==51
with manifest.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
