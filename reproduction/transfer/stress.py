"""Re-encode *before* the previous resize+Q90 preprocessing to stress both paths."""
from features import *
work=Path(sys.argv[1])
rows=read()
m=network()
features=[]
for i in range(0,len(rows),8):
    ims=[falcon_input(np.asarray(enc(Image.fromarray(crop(r,work))))) for r in rows[i:i+8]]
    features.extend(forward(m,ims)[:,0])
np.save(work/'stress.npy',np.array(features))
