from evaluate import *
from features import network,forward,descriptors,crop,falcon_input,enc,Image
def summarize(prefix='external'):
    meta=list(csv.DictReader((ROOT/(prefix+'.csv')).open()))
    assert len(meta)==len(set(r['sha256'] for r in meta))==(74 if prefix=='external' else 100)
    assert not set(r['sha256'] for r in meta).intersection(r['sha256'] for r in rows)
    d=dict(np.load(ROOT/(prefix+'_inputs.npz')))
    y=np.array([int(r['source'] not in ['Kodak','Flickr2K']) for r in meta])
    assert y.sum()==50
    lock=json.loads((ROOT/'locked.json').read_text())
    out=[];items=[]
    for stress in [False,True]:
        condition='recompressed' if stress else 'original'
        for name,conf in lock.items():
            p=predict(d,np.arange(len(y)),get_params(name),conf['weight'],stress)
            for rule,cut in [('cal',conf['threshold']),('default',0.)]:
                if rule=='default' and name!='v4':continue
                z=p>=cut
                out.append(dict(condition=condition,model=name,rule=rule,tp=sum(z & (y==1)),
                                fp=sum(z & (y==0)),auc=roc_auc_score(y,p)))
                for r,v in zip(meta,p):
                    items.append(dict(condition=condition,model=name,rule=rule,file=r['name'],score=v,prediction=int(v>=cut)))
    write(prefix+'_summary.csv',out)
    write(prefix+'_scores.csv',items)

if __name__=='__main__':
    prefix='confirm' if '--confirm' in sys.argv else 'external'
    if '--confirm' in sys.argv:sys.argv.remove('--confirm')
    if len(sys.argv)>1:
        meta=list(csv.DictReader((ROOT/(prefix+'.csv')).open()))
        d={}
        net=network()
        for a,b in [('native','base'),('jpeg','stress')]:
            images=[crop(r,Path(sys.argv[1])) for r in meta]
            if a=='jpeg':images=[np.asarray(enc(Image.fromarray(x))) for x in images]
            d[a]=np.stack([descriptors(x) for x in images])
            d[b]=np.concatenate([forward(net,[falcon_input(x) for x in images[i:i+8]])[:,0] for i in range(0,len(images),8)])
        np.savez_compressed(ROOT/(prefix+'_inputs.npz'),**d)
    summarize(prefix)
