"""Two paths: unchanged FALCON-Net head and native resolution texture statistics."""
from pathlib import Path
import sys,csv,hashlib,io
import numpy as np
from PIL import Image
from scipy.fft import rfft2,irfft2
from scipy.ndimage import uniform_filter
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
def enc(im,q=90):
    b=io.BytesIO()
    im.save(b,'JPEG',quality=q,subsampling=2)
    return Image.open(b).convert('RGB')
def falcon_input(x):
    return np.asarray(enc(Image.fromarray(x).resize((160,160),Image.Resampling.LANCZOS)))
def network():
    import torch
    from resnet import resnet50
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    m=resnet50().cpu()
    path=ROOT.parent/'highres/160/both.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='1c0c6bd689654557eac0ac1dff883a87e7015b6e78b6e853c9005122f0cd3fd0'
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return m.eval().to(memory_format=torch.channels_last)
def forward(m,images):
    import torch
    from run import tensor
    parts=[]
    handle=m.avgpool.register_forward_hook(lambda mod,inp,out:parts.append(out.flatten(1).detach().cpu().numpy()))
    with torch.inference_mode():
        raw=m(tensor(images).to(memory_format=torch.channels_last)).flatten().numpy()
    handle.remove()
    return np.column_stack((raw,parts[0]))

def descriptors(im):
    # High-pass energy and periodic residual correlations in luminance and chroma.
    r,g,b=im.astype(np.float32).transpose(2,0,1)
    n=im.shape[0]
    win=np.hanning(n).astype('f')
    features=[]
    for x in [(.299*r+.587*g+.114*b), (r+ b -2*g)*.5, r-b]:
        d=x-uniform_filter(x,3,mode='reflect')
        rms=np.sqrt(uniform_filter(d*d,9).clip(0)+.25)
        residual=d/rms
        a=np.abs(residual)
        v=np.abs(d)
        result=[]
        for arr in [v,rms]:
            q=np.quantile(arr,[.05,.25,.5,.75,.95])
            result.extend(np.log(.1+q))
        for arr in [residual,a-a.mean()]:
            spec=rfft2(arr*win[None,:]*win[:,None])
            power=spec.real**2+spec.imag**2
            corr=irfft2(power)
            corr/=max(corr[0,0],1.e-6)
            for j in [0,1,2,4,8]:
                for k in [1,2,3,4,5,6,7,8,9,12,16]:
                    if k>=j:
                        result.append((corr[j,k]+corr[j,-k]+corr[k,j]+corr[k,-j])/4)
            # aligned and shift-invariant 2/4/8-pixel periodic energy
            phase=arr.reshape(n//8,8,n//8,8).mean((0,2))
            freq=np.abs(rfft2(phase))
            result.extend(freq[0,1:])
            result.extend(freq[1:5,0])
            result.extend([freq[1,1],freq[2,2],freq[4,4],phase.std()])
            log=np.log1p(power)
            result.extend(log[1:n//2,:].mean(0)[:n//2].reshape(16,-1).mean(1))
            result.extend(log[:n//2,1:].mean(1).reshape(16,-1).mean(1))
        features.extend(result)
    return np.array(features,dtype=np.float32)

def read():
    with (ROOT/'samples.csv').open() as f:return list(csv.DictReader(f))
def crop(r,work):
    x=np.load(work/'crops'/(r['sha256']+'.npy'))
    assert hashlib.sha256(x.tobytes()).hexdigest()==r['sha256']
    return x
if __name__=='__main__':
    work=Path(sys.argv[1])
    rows=read()
    mode=sys.argv[2]
    if mode=='cnn':
        m=network()
        features=[]
        for i in range(0,len(rows),8):
            features.extend(forward(m,[falcon_input(crop(r,work)) for r in rows[i:i+8]]))
    else:
        assert mode in ('native','small','jpeg')
        features=[]
        for i,r in enumerate(rows):
            x=crop(r,work)
            if mode=='small':x=falcon_input(x)
            if mode=='jpeg':x=np.asarray(enc(Image.fromarray(x)))
            features.append(descriptors(x))
            if (i+1)%100==0:print(i+1,flush=True)
    np.save(work/(mode+'.npy'),np.array(features))
