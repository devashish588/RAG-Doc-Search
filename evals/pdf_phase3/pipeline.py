"""Finish the development-only evaluation after visual indexing stops."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase3'
start=time.monotonic()
while True:
    active=[]
    for process in psutil.process_iter(['pid','name','cmdline']):
        try:
            if 'python' in (process.info['name'] or '').lower() and 'evals/pdf_phase3/caption_pages.py' in (process.info['cmdline'] or [])[1:]:active.append(process.pid)
        except psutil.Error:pass
    if not active:break
    if time.monotonic()-start>1800:raise TimeoutError('Visual indexing did not stop')
    time.sleep(5)
index=json.loads((OUT/'runtime/visual_index.json').read_text(encoding='utf-8'))
print('Visual index pages:',len(index),flush=True)
assert len(index)>=140,'Visual hint coverage incomplete; inspect caption logs before evaluation'
files=list((ROOT/'backend').glob('*.py'))+list((ROOT/'frontend').glob('*'))+list((ROOT/'evals/pdf_phase3').glob('*.py'))+[ROOT/'tests/test_local_inference.py']
snapshot={}
for path in files:
    if not path.is_file():continue
    relative=path.relative_to(ROOT)
    dest=OUT/'source_snapshot'/relative
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(path.read_bytes())
    snapshot[str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
(OUT/'evaluation_source_hashes.json').write_text(json.dumps(snapshot,indent=2),encoding='utf-8')
for scope in ('filtered','combined'):
    subprocess.run([sys.executable,'evals/pdf_phase3/run.py','evaluate','--scope',scope],cwd=ROOT,check=True)
subprocess.run([sys.executable,'evals/pdf_phase3/summarize.py'],cwd=ROOT,check=True)
print('DEVELOPMENT REQUESTS COMPLETE; SEMANTIC REVIEW REQUIRED',flush=True)
