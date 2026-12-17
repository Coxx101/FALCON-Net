"""Secondary test: use the complete 1024×1024 image for all new generators."""
import io, os, sys, csv, hashlib
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import torch
from test_new import ROOT, P, read, load, jpeg, tensor
def evaluate(folder):
    src=Path(folder).resolve()
    os.chdir(P/'highres/160')
    net=load('both').to(memory_format=torch.channels_last)
    with (ROOT/'full_scores.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['source','file','score','prediction'])
        for r in read(ROOT/'manifest.csv'):
            raw=(src/r['model']/Path(r['file']).name).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==r['sha256']
            im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert('RGB')
            assert im.size==(1024,1024)
            img=jpeg(im.resize((160,160),Image.Resampling.LANCZOS),90)
            x=tensor([np.asarray(img)]).to(memory_format=torch.channels_last)
            prob=net(x).flatten().sigmoid().item()
            w.writerow([r['model'],r['file'],prob,int(prob>=.5)])
if __name__=='__main__':
    with torch.inference_mode(): evaluate(sys.argv[1])
