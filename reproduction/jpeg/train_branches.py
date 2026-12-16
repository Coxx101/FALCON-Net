"""Match the V2 160px training recipe, leaving both.pt untouched."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run import train

if __name__ == '__main__':
    os.chdir(ROOT / 'highres/160')
    for mode in ('inp', 'lvp'):
        train(mode, batch=16, epochs=6)
