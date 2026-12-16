import torch, csv, time, sys
import numpy as np
from PIL import Image
from io import BytesIO
from resnet import resnet50
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)

def read(path,q=None):
    im=Image.open(path).convert('RGB')
    if q:
        buf=BytesIO()
        im.save(buf,'JPEG',quality=q,subsampling=2)
        im=Image.open(buf).convert('RGB')
    return np.array(im)

def tensor(a):
    x=torch.tensor(np.stack(a)).float()/255
    return ((x-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])).permute(0,3,1,2).contiguous()

def dataset(split,q=None):
    with open('manifest.csv') as f:
        rows=[r for r in csv.DictReader(f) if r['split']==split]
    return tensor([read(r['path'],q) for r in rows]),torch.tensor([float(r['label']) for r in rows])

def model(mode):
    m=resnet50().cpu()
    if mode!='both':
        def mask(module,args):
            a,b=args[0].chunk(2,1)
            return torch.cat([a if mode=='inp' else a*0,b if mode=='lvp' else b*0],1)
        m.conv1.register_forward_pre_hook(mask)
    return m

@torch.no_grad()
def scores(m,x):
    m.eval()
    return torch.cat([m(b).flatten().sigmoid() for b in x.split(16)])

def train(mode,batch=64,epochs=8):
    torch.manual_seed(42)
    m=model(mode)
    opt=torch.optim.AdamW(m.parameters(),lr=.0005)
    loss=torch.nn.BCEWithLogitsLoss()
    x,y=dataset('train')
    v,t=dataset('val')
    best=-1
    with open(mode+'.csv','w') as f:
        print('epoch,train_loss,val_accuracy,seconds',file=f)
        for epoch in range(1,epochs+1):
            start=time.time()
            m.train()
            total=0
            for idx in torch.randperm(len(x)).split(batch):
                opt.zero_grad()
                err=loss(m(x[idx]).flatten(),y[idx])
                err.backward()
                opt.step()
                total+=err.item()*len(idx)
            acc=int(((scores(m,v)>=.5)==t).sum())/len(t)
            if acc>best:
                best=acc
                torch.save(m.state_dict(),mode+'.pt')
            row=[epoch,total/len(x),acc,round(time.time()-start,2)]
            print(mode,*row,flush=True)
            print(*row,sep=',',file=f,flush=True)

def load(mode='both'):
    m=model(mode)
    m.load_state_dict(torch.load(mode+'.pt',map_location='cpu',weights_only=True))
    return m.eval()

if __name__=='__main__':
    if len(sys.argv)>1:
        p=scores(load(),tensor([read(sys.argv[1])]))[0].item()
        print('FAKE' if p>=.5 else 'REAL','fake score',p)
    else:
        for mode in ['both','inp','lvp']: train(mode)
