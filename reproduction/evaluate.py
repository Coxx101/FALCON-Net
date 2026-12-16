from run import dataset,load,scores,read
import torch,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,roc_auc_score

with open('manifest.csv') as f:
    rows=[r for r in csv.DictReader(f) if r['split']=='test']
results=[]
predictions=[]
for mode in ['both','inp','lvp']:
    m=load(mode)
    for q in ([None,95,75,50] if mode=='both' else [None]):
        x,y=dataset('test',q)
        p=scores(m,x).numpy()
        z=p>=.5
        assert np.isfinite(p).all()
        cm=confusion_matrix(y,z).ravel()
        results.append([mode,q or 'original',accuracy_score(y,z),precision_score(y,z,zero_division=0),recall_score(y,z),f1_score(y,z),roc_auc_score(y,p),*cm])
        for r,prob,label in zip(rows,p,z):
            predictions.append([mode,q or 'original',r['path'],r['label'],prob,int(label)])
        if mode=='both' and not q:
            fig,axes=plt.subplots(4,4,figsize=(8,8),layout='constrained')
            inds=[0,1,100,101]
            inp=m.inp(x[inds]).mean(1).detach().numpy()
            lvp=m.local_variation_pattern(x[inds]).mean(1).numpy()
            for j,i in enumerate(inds):
                axes[j,0].imshow(read(rows[i]['path']))
                axes[j,1].imshow(inp[j],cmap='magma',vmin=0,vmax=inp.max())
                axes[j,2].imshow(lvp[j],cmap='viridis',vmin=0,vmax=lvp.max())
                axes[j,3].text(.5,.5,('FAKE' if z[i] else 'REAL')+f'\n{p[i]:.3f}',ha='center',va='center',color='#00796b' if z[i]==y[i] else '#bb4422',fontsize=14)
                axes[j,0].set_ylabel('Real' if i<100 else 'Fake')
                for a in axes[j]:
                    a.set(xticks=[],yticks=[])
                    for edge in a.spines.values(): edge.set_visible(False)
            for a,title in zip(axes[0],['Input','INP','LVP','Class / fake score']): a.set_title(title)
            fig.savefig('features.png',dpi=150)
with open('metrics.csv','w',newline='') as f:
    csv.writer(f).writerows([['model','quality','accuracy','precision','recall','f1','auc','tn','fp','fn','tp']]+results)
with open('predictions.csv','w',newline='') as f:
    csv.writer(f).writerows([['model','quality','file','truth','score','prediction']]+predictions)
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,labels,idx,title in zip(axes,[['Original','Q95','Q75','Q50'],['INP','LVP','Both']],[[0,1,2,3],[4,5,0]],['JPEG recompression','Branch ablation']):
    bars=ax.bar(labels,[100*results[i][2] for i in idx],color=['#17685b' if i==0 else '#407ca0' for i in idx],width=.62)
    ax.bar_label(bars,fmt='%.1f%%',padding=4)
    ax.axhline(50,ls='--',color='#222',lw=.8)
    ax.set(ylim=(0,105),title=title,ylabel='Accuracy (%)')
    ax.spines[['top','right']].set_visible(False)
fig.suptitle('FALCON-Net   /   CIFAKE   •   200 test images',weight='bold')
fig.savefig('accuracy.png',dpi=160)
