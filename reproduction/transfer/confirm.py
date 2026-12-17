"""Fetch only sampled members of the 11GB Flickr2K file via HTTP ranges."""
import os,sys,json,zipfile,hashlib,csv,time,random,io,threading
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen,Request
from pathlib import Path
from PIL import Image,ImageOps
import numpy as np
ROOT=Path(__file__).resolve().parent
work=Path(sys.argv[1])
folder=work/'confirm'
folder.mkdir(exist_ok=True)
FLICKR='https://huggingface.co/datasets/yangtao9009/Flickr2K/resolve/790432e75172aaf1c2c350825fb7b2b821603881/Flickr2K.zip'
def request(url,part=None):
    for k in range(4):
        try:
            headers={} if part is None else {'Range':f'bytes={part[0]}-{part[1]-1}'}
            with urlopen(Request(url,headers=headers),timeout=45) as resp:
                if part:assert resp.status==206
                data=resp.read()
                if part:assert len(data)==part[1]-part[0]
                return data
        except Exception:
            if k==3:raise
            time.sleep(1+k)
class Archive(io.RawIOBase):
    end=11645004887
    def __init__(self):
        self.pos=0
        self.start=self.end-600000
        self.buf=request(FLICKR,(self.start,self.end))
    def seekable(self):return True
    def seek(self,off,whence=0):
        self.pos=[0,self.pos,self.end][whence]+off
        return self.pos
    def tell(self):return self.pos
    def read(self,size=-1):
        a=self.pos
        self.pos=self.end if size<0 else min(self.end,a+size)
        assert self.start<=a
        return self.buf[a-self.start:self.pos-self.start]
with zipfile.ZipFile(Archive()) as f:
    infos={r.filename:r for r in f.infolist() if r.filename.lower().endswith('.png')}
def fetch(r):
    path=folder/Path(r['name']).name
    if path.exists():raw=path.read_bytes()
    elif r['source']=='Flickr2K':
        import struct,zlib
        item=infos[r['name']]
        start=item.header_offset
        chunk=request(FLICKR,(start,start+item.compress_size+1024))
        p=30+sum(struct.unpack_from('<HH',chunk,26))
        raw=chunk[p:p+item.compress_size]
        if item.compress_type==8:raw=zlib.decompress(raw,-15)
        assert zlib.crc32(raw)==item.CRC
    else:raw=request(r['url'])
    im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB')
    assert min(im.size)>=512
    x,y=(im.width-512)//2,(im.height-512)//2
    a=np.asarray(im.crop((x,y,x+512,y+512)))
    key=hashlib.sha256(a.tobytes()).hexdigest()
    if 'sha256' in r:assert r['sha256']==key
    r.update(sha256=key,width=im.width,height=im.height)
    np.save(work/'crops'/(key+'.npy'),a)
    path.write_bytes(raw)
    return r
if __name__=='__main__':
    file=ROOT/'confirm.csv'
    if file.exists():
        with file.open() as f:cases=list(csv.DictReader(f))
    else:
        print(len(infos),list(infos)[:2],flush=True)
        cases=[dict(source='Flickr2K',name=n,url=FLICKR) for n in random.Random(237).sample(sorted(infos),50)]
        repo='lrzjason/ZImageTurboGen'
        rev=json.loads(request('https://huggingface.co/api/datasets/'+repo))['sha']
        cases.extend(dict(source='Z-Image-Turbo',name=f'zimage_{i}.webp',url=f'https://huggingface.co/datasets/{repo}/resolve/{rev}/zimage_{i}.webp') for i in random.Random(237).sample(range(3000),50))
    with ThreadPoolExecutor(5) as pool:
        for i,r in enumerate(pool.map(fetch,cases)):
            if i%10==9: print(i+1,flush=True)
    # Before scoring, replace repeat crops with the next seeded unused Flickr image.
    rng=random.Random(237)
    rng.sample(sorted(infos),50)
    seen=set()
    for i,r in enumerate(cases):
        while r['sha256'] in seen:
            assert r['source']=='Flickr2K'
            name=rng.choice(sorted(set(infos)-{x['name'] for x in cases}))
            r=cases[i]=fetch(dict(source='Flickr2K',name=name,url=FLICKR))
        seen.add(r['sha256'])
    with file.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(cases[0]))
        w.writeheader();w.writerows(cases)
