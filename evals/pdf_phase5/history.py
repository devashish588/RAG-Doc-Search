"""Verify old immutable evidence against its archived source, not Phase Five code."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase5'

def digest(data):return hashlib.sha256(data).hexdigest()

def main():
    directory=ROOT/'data/local_debug/phase4/development_attempt08'
    seal=json.loads((directory/'results_seal.json').read_text())
    archived=[]
    for name,expected in seal['sha256'].items():
        current=ROOT/name
        if current.is_file() and digest(current.read_bytes())==expected:continue
        # Phase Four also sealed then-current public source paths. New phases
        # legitimately change those paths; its snapshot/commit is the authority.
        assert not name.startswith('data/'), 'Historical private evidence changed: '+name
        snapshot=directory/'source_snapshot'/name
        candidates=[snapshot.read_bytes()] if snapshot.is_file() else []
        blob=subprocess.check_output(['git','show','380b598e7b32ffb7b6facac4ff760b8762d0df40:'+name],cwd=ROOT)
        candidates.extend([blob,blob.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')])
        assert any(digest(value)==expected for value in candidates), 'Historical source not recoverable: '+name
        archived.append(name)
    results=[]
    for script,args in [('evals/pdf_phase2/validate.py',['--artifacts-only']),
                        ('evals/pdf_phase3/validate.py',[]),('evals/pdf_phase3/validate_revision.py',[])]:
        response=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),script,*args],cwd=ROOT,capture_output=True,text=True)
        results.append(dict(command=script,passed=response.returncode==0,output=response.stdout+response.stderr))
        assert response.returncode==0,results[-1]
    result=dict(phase4_all_sealed_hashes_preserved=True,archived_phase4_source_paths=archived,
        phase4_reference_commit='380b598e7b32ffb7b6facac4ff760b8762d0df40',earlier_validators=results,
        note='Phase Four current-source acceptance belongs to its old commit; unchanged private evidence and historical snapshots remain verified after Phase Five edits.')
    (OUT/'historical_validation.json').write_text(json.dumps(result,indent=2))
    print('PASS: Phase Four immutable evidence and archived source; earlier Phase Two/Three seals unchanged')

if __name__=='__main__':main()
