"""Serve Phase Seven evidence on a dedicated loopback port."""
import hashlib
import json
import os

from evals.pdf_phase7_evidence.config import ROOT,OUT,PORT,configure


def source_hashes():
    paths=list((ROOT/'backend').glob('*.py'))+list((ROOT/'evals/pdf_phase7_evidence').glob('*.py'))
    paths+=list((ROOT/'frontend').glob('*'))+[ROOT/'requirements.txt',ROOT/'docs/PHASE7_EVIDENCE_PROMPT.md']
    paths+=list((ROOT/'tests').glob('test_*.py'))
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}


if __name__=='__main__':
    configure();OUT.mkdir(parents=True,exist_ok=True)
    hashes=source_hashes()
    snapshot=OUT/'source_snapshots'/hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    for name,digest in hashes.items():
        target=snapshot/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert hashlib.sha256(target.read_bytes()).hexdigest()==digest
        else:target.write_bytes((ROOT/name).read_bytes())
    (OUT/'running_source.json').write_text(json.dumps(dict(pid=os.getpid(),sha256=hashes,snapshot=str(snapshot)),indent=2))
    import uvicorn
    uvicorn.run('backend.main:app',host='127.0.0.1',port=PORT)
