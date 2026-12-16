import zipfile,random,sys,hashlib,csv
from pathlib import Path
from PIL import Image
from io import BytesIO
rng=random.Random(42)
seen=set()
rows=[]
with zipfile.ZipFile(sys.argv[1]) as z:
    files=z.namelist()
    for label,name in enumerate(['REAL','FAKE']):
        for folder,splits in [('train',[('train',800),('val',100)]),('test',[('test',100)])]:
            pool=sorted(f for f in files if f.startswith(folder+'/'+name+'/') and f.endswith('.jpg'))
            rng.shuffle(pool)
            for split,n in splits:
                for i in range(n):
                    while True:
                        source=pool.pop()
                        data=z.read(source)
                        im=Image.open(BytesIO(data)).convert('RGB')
                        assert im.size==(32,32)
                        key=hashlib.sha256(im.tobytes()).hexdigest()
                        if key not in seen: break
                    seen.add(key)
                    path=Path('data',split,name,str(i)+'.jpg')
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_bytes(data)
                    rows.append([split,label,path.as_posix(),source,key])
with open('manifest.csv','w',newline='') as f:
    csv.writer(f).writerows([['split','label','path','source','pixel_sha256']]+rows)
