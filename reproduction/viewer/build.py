"""Build a static, read-only explorer. Serve only the generated directory."""
import csv, json, shutil, sys
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
out=Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=True,parents=True)
with open(root/'jpeg/metrics.csv') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==96
html=(here/'template.html').read_text()
(out/'index.html').write_text(html.replace('__METRICS__',json.dumps(rows)))
for p in [root/'jpeg/JPEG-study.pdf',root/'jpeg/metrics.csv',root/'highres/features.png']:
    shutil.copy(p,out/p.name)
