"""Versioned development runs; one frozen held-out evaluation, no silent retries."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path
import httpx

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase5'
NAMES=['7th class General Science Mini Book.pdf','7th class Mathematics Mini Book.pdf',
    '7th class Mathematics Performace Checker.pdf','7th class Mathematics.pdf','worst cases, 7th science.pdf']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check_source(hashes):
    for name,expected in hashes.items():
        assert sha(ROOT/name)==expected, 'Source changed: '+name

def main(args):
    assert re.fullmatch('[a-z0-9_-]+',args.label)
    running=json.loads((OUT/'running_source.json').read_text())
    check_source(running['sha256'])
    if args.split=='held_out':
        freeze=json.loads((OUT/'acceptance_freeze.json').read_text())
        check_source(freeze['source_sha256'])
        check_source(freeze['corpus_sha256'])
        assert running['sha256']==freeze['running_source_sha256']
        assert args.label=='held_out_once', 'Only the single frozen held-out run is allowed'
        assert sha(OUT/'runtime_final/document_registry.json')==freeze['registry_sha256']
        assert sha(OUT/'runtime_final/visual_index.json')==freeze['visual_index_sha256']
    directory=OUT/args.label
    directory.mkdir(exist_ok=True)
    provenance=directory/'source_hashes.json'
    if provenance.exists():
        assert json.loads(provenance.read_text())['sha256']==running['sha256'], 'Use a new run label'
    else:
        assert not any((directory/f'{s}.json').exists() for s in ('filtered','combined'))
        provenance.write_text(json.dumps(running,indent=2))
        for name in running['sha256']:
            dest=directory/'source_snapshot'/name
            dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/name).read_bytes())
    path=ROOT/'evals/pdf_phase1'/f'{args.split}.json'
    original=json.loads((ROOT/'evals/pdf_phase1/freeze.json').read_text())
    assert sha(path)==original[args.split+'_sha256']
    # Held-out labels are accessed only after the immutable acceptance freeze.
    cases=json.loads(path.read_text(encoding='utf8'))
    assert len(cases)==(60 if args.split=='development' else 40)
    assert all(c['split']==args.split for c in cases)
    with httpx.Client(base_url='http://127.0.0.1:9831',timeout=240,trust_env=False) as client:
        for scope in ('filtered','combined'):
            output=directory/f'{scope}.json'
            if output.exists() and not args.resume:
                raise RuntimeError('Existing run; explicit unchanged-source resume required')
            rows=json.loads(output.read_text(encoding='utf8')) if output.exists() else []
            done={r['case_id']for r in rows}
            for case in cases:
                if case['id'] in done:continue
                check_source(running['sha256'])
                payload=dict(question=case['question'],retrieval_mode='hybrid',
                    top_k_dense=5,top_k_sparse=5,top_k_fused=5,top_k_final=5)
                if scope=='filtered':payload['source']=NAMES[case['scope_document']-1]
                start=time.monotonic()
                try:
                    response=client.post('/v1/ask',json=payload)
                    code,value=response.status_code,response.json()
                except (httpx.HTTPError,ValueError) as exc:
                    code,value=0,dict(status='failed',answer='Transport failure: '+str(exc))
                rows.append(dict(case_id=case['id'],scope=scope,request=payload,
                    http_status=code,latency_seconds=round(time.monotonic()-start,3),response=value))
                output.write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf8')
                print(scope,case['id'],value.get('status'),value.get('answer','').encode('ascii','backslashreplace').decode(),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--split',choices=['development','held_out'],default='development')
    parser.add_argument('--label',required=True);parser.add_argument('--resume',action='store_true')
    main(parser.parse_args())
