"""Freeze coefficients and cutoffs before measuring the new test set."""
from study import *
CONFIG={
    'v4':None,
    'v5':('sdxl','both','linear',.1),
    'native_only':('sdxl','both','linear',0.),
    'mixed':('mixed','both','rbf',.1),
    'adapted':('all4','both','linear',.1),
}
def predict(d,idx,params,w,stress=False):
    base=d['stress' if stress else 'base'][idx]
    if not params:return base
    return scores(d['jpeg' if stress else 'native'][idx],base,params,w)
def data(work):
    return {k:np.load(work/(k+'.npy')) for k in ['native','jpeg','stress']} | {'base':np.load(work/'cnn.npy')[:,0]}
if __name__=='__main__':
    d=data(Path(sys.argv[1]))
    cuts={}
    for name,setting in CONFIG.items():
        weight=0
        params={}
        if setting:
            train,kind,method,weight=setting
            params=learn(d,train,kind,method)
            np.savez_compressed(ROOT/(name+'.npz'),**params)
        sc=predict(d,split=='cal',params,weight)
        # Midpoint, exactly six of sixty calibration photos above threshold.
        threshold=np.sort(sc)[-7:-5].mean()
        assert len(sc)==60 and (sc>=threshold).sum()==6
        cuts[name]=dict(config=setting,weight=weight,threshold=float(threshold))
    (ROOT/'locked.json').write_text(json.dumps(cuts,indent=2)+'\n')
    # Save extracted descriptors for reproducing fit/metrics without raw downloads.
    np.savez_compressed(ROOT/'inputs.npz',**d)
