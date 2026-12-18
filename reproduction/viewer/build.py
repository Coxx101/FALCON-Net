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
gen=root/'generators'
def rows_for(name):
    with (gen/name).open() as f:return json.dumps(list(csv.DictReader(f)))
(out/'generators.html').write_text((here/'generators.html').read_text().replace('__RESULTS__',rows_for('summary.csv')).replace('__VIEWS__',rows_for('views.csv')))
for file in ['summary.csv','manifest.csv']:
    shutil.copy(gen/file,out/file)
study=root/'transfer'
def load_study(file):
    with (study/file).open() as f:return list(csv.DictReader(f))
result={key:load_study(key+'summary.csv') for key in ('','external_','confirm_')}
(out/'transfer.html').write_text((here/'transfer.html').read_text().replace('__DATA__',json.dumps(result)))
for key in result:
    shutil.copy(study/(key+'summary.csv'),out/('v5-'+key+'summary.csv'))
for name in ('references.html','references.pdf','FALCON.bib','references.md'):
    shutil.copy(root/'references'/name,out/name)
shutil.copy(study/'README.md',out/'transfer-notes.md')
