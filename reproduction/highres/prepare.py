import zipfile,io,random,hashlib,csv,sys
from pathlib import Path
from PIL import Image,ImageOps
import numpy as np
rng=random.Random(42)
z=zipfile.ZipFile(sys.argv[1])
assert hashlib.file_digest(open(sys.argv[1],'rb'),'sha256').hexdigest()=='02a1b0c36ee7c5423e36ed3eaf5706acba68ffc94ae6b3ba1982fc60cc4664af'
hashes=[]
rows=[]
for cat in ['animals','city','food','nature','people']:
    for label,folder in enumerate(['real_dataset','Ai_generated_dataset']):
        pool=sorted(f for f in z.namelist() if f.startswith(folder+'/'+cat+'/'))
        rng.shuffle(pool)
        n=0
        for source in pool:
            im=ImageOps.exif_transpose(Image.open(io.BytesIO(z.read(source)))).convert('RGB')
            w,h=im.size
            if min(w,h)<512: continue
            x,y=(w-512)//2,(h-512)//2
            patch=im.crop((x,y,x+512,y+512))
            a=np.asarray(patch.convert('L').resize((9,8)))
            key=int.from_bytes(np.packbits(a[:,1:]>a[:,:-1]),'big')
            if any((key^b).bit_count()<=5 for b in hashes): continue
            hashes.append(key)
            split='train' if n<30 else 'val' if n<35 else 'test'
            file=f'data/{cat}_{label}_{n}.jpg'
            for size in [160,32]:
                path=Path(str(size),file)
                path.parent.mkdir(exist_ok=True,parents=True)
                patch.resize((size,size),Image.Resampling.LANCZOS).save(path,quality=90,subsampling=2)
            rows.append([split,label,file,source,w,h,hex(key)])
            n+=1
            if n==45: break
        print(cat,label,n,flush=True)
        assert n==45
for size in [160,32]:
    with open(f'{size}/manifest.csv','w',newline='') as f:
        csv.writer(f).writerows([['split','label','path','source','width','height','dhash']]+rows)
