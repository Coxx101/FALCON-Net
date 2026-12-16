"""Create matched 512px JPEG test crops without resizing."""
import csv,sys,zipfile,io
from pathlib import Path
from PIL import Image,ImageOps
with zipfile.ZipFile(sys.argv[1]) as z,open('160/manifest.csv') as f:
    for row in csv.DictReader(f):
        if row['split']!='test': continue
        im=ImageOps.exif_transpose(Image.open(io.BytesIO(z.read(row['source'])))).convert('RGB')
        x,y=(im.width-512)//2,(im.height-512)//2
        path=Path('512',row['path'])
        path.parent.mkdir(parents=True,exist_ok=True)
        im.crop((x,y,x+512,y+512)).save(path,quality=90,subsampling=2)
