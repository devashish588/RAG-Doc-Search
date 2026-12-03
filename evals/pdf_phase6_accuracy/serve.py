"""Phase Six server over the preserved five-PDF corpus, with separate metadata."""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from evals.pdf_phase5 import serve as config

OUT=ROOT/'data/local_debug/phase6_accuracy'
os.environ['HF_HUB_OFFLINE']='1'

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    paths=list((ROOT/'backend').glob('*.py'))+list((ROOT/'frontend').glob('*'))
    paths+=list((ROOT/'evals/pdf_phase6_accuracy').glob('*.py'))
    paths += [ROOT/'tests/test_phase6_accuracy.py',ROOT/'docs/PHASE6_ACCURACY_PROMPT.md',ROOT/'requirements.txt']
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}
    snapshot=OUT/'source_snapshots'/hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    for name,digest in hashes.items():
        destination=snapshot/name;destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists():assert hashlib.sha256(destination.read_bytes()).hexdigest()==digest
        else:destination.write_bytes((ROOT/name).read_bytes())
    (OUT/'running_source.json').write_text(json.dumps(dict(pid=os.getpid(),sha256=hashes,
        snapshot_directory=str(snapshot),
        corpus=str(config.OUT/'runtime_final'),parent_commit='a085a5d4d99a329ed2ac3bc6a007045dffa5e969'),indent=2))
    import uvicorn
    uvicorn.run('backend.main:app',host='127.0.0.1',port=9831)
