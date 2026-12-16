"""Recover pre-JPEG 160px inputs from the original Kaggle archive."""
import csv
import hashlib
import io
import sys
import zipfile
from pathlib import Path
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / 'highres/160'
ARCHIVE_HASH = '02a1b0c36ee7c5423e36ed3eaf5706acba68ffc94ae6b3ba1982fc60cc4664af'

def test_rows():
    with (V2 / 'manifest.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == 'test']
    assert len(rows) == len({r['source'] for r in rows}) == 100
    return rows

def compress(image, quality):
    buf = io.BytesIO()
    image.save(buf, 'JPEG', quality=quality, subsampling=2)
    return buf.getvalue()

def prepare(archive):
    with open(archive, 'rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == ARCHIVE_HASH
    (HERE / 'data').mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z, (HERE / 'inputs.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['source','label','format','width','height','path','rgb_sha256'])
        for r in test_rows():
            raw = Image.open(io.BytesIO(z.read(r['source'])))
            image = ImageOps.exif_transpose(raw).convert('RGB')
            x, y = (image.width-512)//2, (image.height-512)//2
            patch = image.crop((x,y,x+512,y+512)).resize((160,160), Image.Resampling.LANCZOS)
            assert compress(patch,90) == (V2 / r['path']).read_bytes()
            path = Path(r['path']).with_suffix('.png')
            patch.save(HERE / path)
            writer.writerow([r['source'],r['label'],raw.format,*image.size,path.as_posix(),
                             hashlib.sha256(patch.tobytes()).hexdigest()])

if __name__ == '__main__':
    prepare(sys.argv[1])
