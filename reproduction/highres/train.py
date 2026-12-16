from pathlib import Path
import sys,os
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from run import train
for size in (160,32):
    os.chdir(root/str(size))
    print(size,flush=True)
    train('both',batch=16,epochs=6)
