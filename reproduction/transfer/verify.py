"""Replay all tables. Optionally check the single-image pipeline on real source files."""
from evaluate import evaluate,ROOT
from eval_external import summarize
import csv,sys
from pathlib import Path

def check():
    files=['summary.csv','scores.csv','changes.csv','external_scores.csv','external_summary.csv','confirm_scores.csv','confirm_summary.csv']
    orig=[(ROOT/f).read_bytes() for f in files]
    evaluate()
    summarize()
    summarize('confirm')
    assert orig==[(ROOT/f).read_bytes() for f in files]
    def read(name):
        with (ROOT/name).open() as f:return list(csv.DictReader(f))
    test=read('samples.csv')+read('external.csv')+read('confirm.csv')
    assert len(test)==len({r['sha256'] for r in test})==1274
    if len(sys.argv)>1:
        from PIL import Image
        from predict import Detector
        detector=Detector()
        saved={r['file']:r for r in read('confirm_scores.csv') if r['condition']=='recompressed' and r['model']=='adapted'}
        for row in read('confirm.csv')[::9]:
            pred=detector.predict(Image.open(Path(sys.argv[1])/'confirm'/Path(row['name']).name))
            assert (pred['prediction']=='AI')==bool(int(saved[row['name']]['prediction']))
            assert abs(pred['score']-float(saved[row['name']]['score']))<.001
        print('Single-image and batch scores verified.')
    print('Rows and metrics match. No exact overlap across all 1274 crops.')
if __name__=='__main__':check()
