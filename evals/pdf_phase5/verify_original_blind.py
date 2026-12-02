"""Verify historical blind evidence integrity; does NOT certify accuracy acceptance."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase5'

def main():
    seal=json.loads((OUT/'original_blind_seal.json').read_text(encoding='utf8'))
    errors=[]
    for name,expected in seal['sha256'].items():
        path=ROOT/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            errors.append(name)
    result=dict(integrity_passed=not errors,sealed_file_count=len(seal['sha256']),
        mismatches=errors,original_blind_summary=seal['summary'],
        note='Integrity preserves the original failed acceptance result; it does not turn it into a pass.')
    target=OUT/'remediation';target.mkdir(parents=True,exist_ok=True)
    (target/'original_blind_integrity.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
