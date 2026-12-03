"""Versioned development and EXPOSED known-question diagnostics, never blind."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path
import httpx

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase6_accuracy'
NAMES=['7th class General Science Mini Book.pdf','7th class Mathematics Mini Book.pdf',
    '7th class Mathematics Performace Checker.pdf','7th class Mathematics.pdf','worst cases, 7th science.pdf']

def main(args):
    assert re.fullmatch('[a-z0-9_-]+',args.label)
    running=json.loads((OUT/'running_source.json').read_text())
    def check():
        for name,digest in running['sha256'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    check()
    split='held_out' if args.split=='known_questions' else 'development'
    path=ROOT/f'evals/pdf_phase1/{split}.json'
    freeze=json.loads((ROOT/'evals/pdf_phase1/freeze.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==freeze[split+'_sha256']
    cases=json.loads(path.read_text(encoding='utf8'))
    directory=OUT/args.label/args.split;directory.mkdir(parents=True,exist_ok=True)
    assert not any((directory/f'{scope}.json').exists() for scope in ('filtered','combined')),'Use a new run label'
    (directory/'provenance.json').write_text(json.dumps(dict(evaluation_kind=args.split+'_not_blind',running=running),indent=2))
    with httpx.Client(base_url='http://127.0.0.1:9831',timeout=240,trust_env=False) as client:
        for scope in ('filtered','combined'):
            rows=[]
            for case in cases:
                check()
                payload=dict(question=case['question'],retrieval_mode='hybrid',top_k_dense=5,
                    top_k_sparse=5,top_k_fused=5,top_k_final=5)
                if scope=='filtered':payload['source']=NAMES[case['scope_document']-1]
                start=time.monotonic()
                try:
                    response=client.post('/v1/ask',json=payload);code,value=response.status_code,response.json()
                except (httpx.HTTPError,ValueError) as exc:
                    code,value=0,dict(status='failed',answer=str(exc))
                rows.append(dict(case_id=case['id'],scope=scope,request=payload,http_status=code,
                    latency_seconds=round(time.monotonic()-start,3),response=value))
                (directory/f'{scope}.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf8')
                print(scope,case['id'],value.get('status'),value.get('answer','').encode('ascii','backslashreplace').decode(),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--label',required=True)
    parser.add_argument('--split',choices=['development','known_questions'],required=True)
    main(parser.parse_args())
