"""Fixed test images, each second encode starts from its own first-stage RGB."""
import csv
import hashlib
import io
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from prepare import HERE, V2, compress, test_rows
sys.path.insert(0, str(HERE.parent))
from run import load, tensor

FIRST = (90, 75, 95, 0)
SECOND = (0, 95, 90, 85, 80, 75, 70, 50)
MODES = ('both', 'inp', 'lvp')

def reencode(images, q):
    if not q:
        return images
    return [Image.open(io.BytesIO(compress(im, q))).convert('RGB') for im in images]

def inputs():
    with (HERE / 'inputs.csv').open() as f:
        rows = list(csv.DictReader(f))
    images = []
    for row, ref in zip(rows, test_rows(), strict=True):
        assert row['source'] == ref['source'] and row['label'] == ref['label']
        im = Image.open(HERE / row['path']).convert('RGB')
        assert hashlib.sha256(im.tobytes()).hexdigest() == row['rgb_sha256']
        assert compress(im, 90) == (V2 / ref['path']).read_bytes()
        images.append(im)
    return images, rows

@torch.inference_mode()
def evaluate(mode):
    os.chdir(V2)
    images, rows = inputs()
    m = load(mode).to(memory_format=torch.channels_last)
    # Duplicate conditions (0 -> q vs q -> 0) have exactly the same pixels.
    cache = {}
    with (HERE / f'{mode}_scores.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow('mode q1 q2 source truth fake_score prediction'.split())
        for q1 in FIRST:
            base = reencode(images, q1)
            for q2 in SECOND:
                key = tuple(q for q in (q1,q2) if q)
                if key not in cache:
                    pictures = reencode(base, q2)
                    x = tensor([np.asarray(i) for i in pictures]).to(memory_format=torch.channels_last)
                    cache[key] = torch.cat([m(batch).flatten().sigmoid() for batch in x.split(8)]).numpy()
                p = cache[key]
                assert np.isfinite(p).all()
                for r, score in zip(rows, p, strict=True):
                    writer.writerow([mode,q1,q2,r['source'],r['label'],float(score),int(score>=0.5)])
                f.flush()
                print(mode,q1,q2,flush=True)

if __name__ == '__main__':
    for mode in sys.argv[1:] or MODES:
        assert mode in MODES
        evaluate(mode)
