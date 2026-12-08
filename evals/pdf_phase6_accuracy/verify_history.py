"""Historical integrity checks permit intentional changes only via archived Git bytes."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase6_accuracy'

def main():
    original=json.loads((ROOT/'data/local_debug/phase5/original_blind_seal.json').read_text())
    for name,digest in original['sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    checkpoint=json.loads((ROOT/'data/local_debug/phase5/remediation/checkpoint_seal.json').read_text())
    archived=[]
    for name,digest in checkpoint['sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest:continue
        value=subprocess.check_output(['git','show','a085a5d:'+name.replace('\\','/')])
        candidates=[value,value.replace(b'\r\n',b'\n'),value.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')]
        assert any(hashlib.sha256(candidate).hexdigest()==digest for candidate in candidates),name
        archived.append(name)
    OUT.mkdir(parents=True,exist_ok=True)
    record=dict(original_blind_files=len(original['sha256']),phase5_checkpoint_files=len(checkpoint['sha256']),
        original_blind_accuracy=original['summary']['accuracy'],historical_source=archived,
        historical_commit='a085a5d4d99a329ed2ac3bc6a007045dffa5e969',passed=True)
    (OUT/'historical_integrity.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))

if __name__=='__main__':main()
