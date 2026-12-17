"""Draw a fixed sample without using detector scores. Archive raw PNGs outside Git."""
import csv,hashlib,io,json,random,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parent
OUT=Path(sys.argv[1]).resolve()
OUT.mkdir(exist_ok=True,parents=True)
repos={m:f'grspo/GenEval2_{m}_seed42_guidance4.0_steps50_resolution1024x1024_num_images1' for m in ['FLUX.1-dev','FLUX.2-dev','Qwen-Image']}
repos['Nano Banana Pro']='ash12321/nano-banana-pro-generated-1k'
def get(url):
    for trial in range(4):
        try:
            with urlopen(url,timeout=35) as f: return f.read()
        except Exception:
            if trial==3:raise
            time.sleep(2**trial)
def sha(data): return hashlib.sha256(data).hexdigest()
def download(r):
    target=OUT/r['model']/Path(r['file']).name
    target.parent.mkdir(exist_ok=True)
    url=f"https://huggingface.co/datasets/{r['repo']}/resolve/{r['revision']}/{r['file']}"
    if target.exists():
        raw=target.read_bytes()
    else:
        raw=get(url)
    im=Image.open(io.BytesIO(raw))
    im.load()
    if 'sha256' in r: assert sha(raw)==r['sha256']
    target.write_bytes(raw)
    assert im.format=='PNG' and min(im.size)>=512
    if 'A' in im.getbands(): assert im.getchannel('A').getextrema()==(255,255)
    im=ImageOps.exif_transpose(im).convert('RGB')
    r.update(sha256=sha(raw),width=im.width,height=im.height)
    x,y=(im.width-512)//2,(im.height-512)//2
    patch=im.crop((x,y,x+512,y+512)).resize((160,160),Image.Resampling.LANCZOS)
    r['crop_sha256']=sha(patch.tobytes())
    path=ROOT/'data'/r['model']/target.name
    path.parent.mkdir(exist_ok=True,parents=True)
    patch.save(path)
    return r
def select():
    numbers=random.Random(42).sample(range(800),50)
    prompts={}
    rows=[]
    for m,repo in repos.items():
        info=json.loads(get('https://huggingface.co/api/datasets/'+repo))
        rev=info['sha']
        if m!='Nano Banana Pro':
            meta=get(f'https://huggingface.co/datasets/{repo}/resolve/{rev}/images/metadata.jsonl')
            byfile={x['file_name']:x['prompt'] for x in map(json.loads,meta.splitlines())}
            names=[f'images/{i:06}.png' for i in numbers]
        else:
            names=random.Random(42).sample(sorted(i['rfilename'] for i in info['siblings'] if i['rfilename'].endswith('.png')),50)
        for name in names:
            prompt=''
            if m!='Nano Banana Pro':
                prompt=byfile[Path(name).name]
                assert prompts.setdefault(name,prompt)==prompt
            rows.append(dict(model=m,repo=repo,revision=rev,file=name,prompt=prompt))
    return rows
manifest=ROOT/'manifest.csv'
rows=list(csv.DictReader(manifest.open())) if manifest.exists() else select()
with ThreadPoolExecutor(6) as pool:
    for i,r in enumerate(pool.map(download,rows),1):
        if i%10==0:print(i,r['model'],flush=True)
assert len(set(r['crop_sha256'] for r in rows))==200
with manifest.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
