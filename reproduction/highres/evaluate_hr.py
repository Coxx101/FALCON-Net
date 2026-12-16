from pathlib import Path
import sys,os,csv
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from sklearn.metrics import roc_auc_score,confusion_matrix
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from run import read,load,tensor,scores

def write(name,header,rows):
    with open(root/name,'w',newline='') as f:
        csv.writer(f).writerows([header.split()]+rows)

def features(m,imgs,prob):
    ids=[0,10,20,30]
    x=tensor([imgs[i] for i in ids])
    fig,axes=plt.subplots(4,3,figsize=(7,9),layout='constrained')
    for j,col in enumerate([np.array(imgs)[ids],m.inp(x).mean(1).numpy(),m.local_variation_pattern(x).mean(1).numpy()]):
        for k,i in enumerate(ids):
            ax=axes[k,j]
            ax.imshow(col[k],cmap='magma' if j==1 else 'viridis',vmin=0,vmax=col.max())
            ax.set(xticks=[],yticks=[])
            if not k: ax.set_title(['Input','INP','LVP'][j])
            if not j: ax.set_ylabel(('Real' if y[i]==0 else 'AI')+f' / score {prob[i]:.3f}')
    fig.savefig(root/'features.png',dpi=150)

assert (root/'32/manifest.csv').read_bytes()==(root/'160/manifest.csv').read_bytes()
with open(root/'160/manifest.csv') as f:
    rows=[r for r in csv.DictReader(f) if r['split']=='test']
y=np.array([int(r['label']) for r in rows])
metrics=[]
pred=[]
for train,size in [(32,32),(160,160),(160,512)]:
    os.chdir(root/str(train))
    m=load()
    for q in ([None,95,75,50] if size!=512 else [None]):
        imgs=[read(root/str(size)/r['path'],q) for r in rows]
        p=torch.cat([scores(m,tensor(imgs[i:i+4])) for i in range(0,len(rows),4)]).numpy()
        assert np.isfinite(p).all()
        z=(p>=.5).astype(int)
        tn,fp,fn,tp=confusion_matrix(y,z).ravel()
        key=[train,size,q or 'base']
        metrics.append(key+[(z==y).mean(),roc_auc_score(y,p),tn,fp,fn,tp])
        print(metrics[-1],flush=True)
        pred.extend([key+[r['source'],a,b,c] for r,a,b,c in zip(rows,y,p,z)])
        if size==160 and not q: features(m,imgs,p)
write('metrics.csv','train_px test_px quality accuracy auc tn fp fn tp',metrics)
write('predictions.csv','train_px test_px quality source truth fake_score prediction',pred)
fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
for i,c in enumerate(['#48658d','#007e69']):
    group=metrics[i*4:i*4+4]
    bars=ax.bar(np.arange(4)+(.19 if i else -.19),[100*r[3] for r in group],.36,label=str(group[0][0])+' px',color=c)
    ax.bar_label(bars,fmt='%.0f%%',padding=3)
ax.set(xticks=range(4),xticklabels=['Base (Q90)','Q95','Q75','Q50'],ylim=(0,113),ylabel='Accuracy (%)')
ax.legend(ncol=2,loc='lower left')
ax.spines[['top','right']].set_visible(False)
ax.set_title('FALCON-Net   /   JPEG recompression on 100 matched images')
fig.savefig(root/'accuracy.png',dpi=160)
