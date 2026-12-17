"""Single-image inference with the frozen transfer study. No path metadata in the score."""
import argparse,json
from PIL import Image,ImageOps
import numpy as np
from features import ROOT,enc,network,forward,descriptors,falcon_input
from compare import apply

def center(im):
    im=ImageOps.exif_transpose(im).convert('RGB')
    if min(im.size)<512: raise ValueError('输入短边应至少为 512 像素，本模型未验证放大小图的表现。')
    x,y=(im.width-512)//2,(im.height-512)//2
    return np.asarray(im.crop((x,y,x+512,y+512)))

class Detector:
    def __init__(self,variant='adapted',recompress=True):
        self.recompress=recompress
        self.name=variant
        conf=json.loads((ROOT/'locked.json').read_text())[variant]
        self.weight=conf['weight']
        self.threshold=conf['threshold']
        self.net=network() if variant!='native_only' else None
        self.params=None if variant=='v4' else dict(np.load(ROOT/(variant+'.npz')))
    def score(self,im):
        x=center(im)
        if self.recompress:x=np.asarray(enc(Image.fromarray(x)))
        z=forward(self.net,[falcon_input(x)])[0,0] if self.net is not None else 0.
        if self.params is None:return float(z)
        return float(apply(descriptors(x)[None,:],self.params)[0]+self.weight*np.clip(z,-6,6))
    def predict(self,im):
        z=self.score(im)
        return dict(model=self.name,preencode=self.recompress,score=z,threshold=self.threshold,
                    prediction='AI' if z>=self.threshold else 'Real')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('image')
    parser.add_argument('--variant',choices=['v4','v5','mixed','adapted','native_only'],default='adapted')
    parser.add_argument('--original',action='store_true',help='Skip the extra 512px JPEG encoding.')
    args=parser.parse_args()
    print(json.dumps(Detector(args.variant,not args.original).predict(Image.open(args.image)),indent=2))
