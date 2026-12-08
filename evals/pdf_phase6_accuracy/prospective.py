"""A prospective, source-frozen evaluation; questions are authored only afterward."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import re
import time
from datetime import datetime,timezone
from pathlib import Path
import httpx

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase6_accuracy/prospective02'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def sources(hashes):
    for name,digest in hashes.items():assert sha(ROOT/name)==digest,name

def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'freeze.json').exists() and not (OUT/'cases.json').exists()
    running=json.loads((OUT.parent/'running_source.json').read_text())
    sources(running['sha256'])
    files=list((ROOT/'backend').glob('*.py'))+list((ROOT/'frontend').glob('*'))
    files+=list((ROOT/'evals/pdf_phase6_accuracy').glob('*.py'))+[ROOT/'tests/test_phase6_accuracy.py',ROOT/'docs/PHASE6_ACCURACY_PROMPT.md',ROOT/'requirements.txt']
    hashes={str(p.relative_to(ROOT)):sha(p) for p in files if p.is_file()}
    previous=json.loads((ROOT/'data/local_debug/phase5/acceptance_freeze.json').read_text())
    sources(previous['corpus_sha256'])
    with httpx.Client(base_url='http://127.0.0.1:11435',trust_env=False,timeout=10) as client:
        model=next(m for m in client.get('/api/tags').json()['models']if m['name']=='qwen3-vl:4b-instruct')
        runtime=client.get('/api/version').json()
    value=dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),source_sha256=hashes,
        corpus_sha256=previous['corpus_sha256'],registry_sha256=previous['registry_sha256'],
        visual_index_sha256=previous['visual_index_sha256'],model=model,runtime=runtime,
        dependencies=sorted({d.metadata['Name']+'=='+d.version for d in metadata.distributions()},key=str.lower),
        criteria=previous['criteria'],configuration=previous['configuration'],
        evaluation_kind='prospective_after_source_freeze_same_five_PDFs_not_external_blind',
        construction='Assistant will author new source-verified questions after this freeze. Same-assistant authoring limits independence. No tuning on these outcomes.')
    (OUT/'freeze.json').write_text(json.dumps(value,indent=2))
    print('Prospective source frozen before question file creation:',value['frozen_at_utc'])

def run():
    frozen=json.loads((OUT/'freeze.json').read_text());sources(frozen['source_sha256']);sources(frozen['corpus_sha256'])
    dataset=json.loads((OUT/'cases.json').read_text(encoding='utf8'))
    assert datetime.fromisoformat(dataset['authored_at_utc'])>datetime.fromisoformat(frozen['frozen_at_utc'])
    cases=dataset['cases'];assert len({c['id']for c in cases})==len(cases)
    assert {c['document']for c in cases}=={1,2,3,4,5}
    from evals.pdf_phase6_accuracy.run import NAMES
    with httpx.Client(base_url='http://127.0.0.1:9831',timeout=240,trust_env=False) as client:
        for scope in ('filtered','combined'):
            target=OUT/f'{scope}.json';assert not target.exists(),'Prospective evaluation is executed once'
            rows=[]
            for case in cases:
                sources(frozen['source_sha256'])
                payload=dict(question=case['question'],retrieval_mode='hybrid',top_k_dense=5,top_k_sparse=5,top_k_fused=5,top_k_final=5)
                if scope=='filtered':payload['source']=NAMES[case['document']-1]
                start=time.monotonic()
                try:
                    response=client.post('/v1/ask',json=payload);code,value=response.status_code,response.json()
                except (httpx.HTTPError,ValueError) as exc:code,value=0,dict(status='failed',answer=str(exc))
                rows.append(dict(case_id=case['id'],scope=scope,request=payload,http_status=code,
                    latency_seconds=round(time.monotonic()-start,3),response=value))
                target.write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf8')
                print(scope,case['id'],value.get('status'),value.get('answer','').encode('ascii','backslashreplace').decode(),flush=True)
    sources(frozen['corpus_sha256'])

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','run'])
    parser.add_argument('--label',default='prospective02')
    args=parser.parse_args();assert re.fullmatch('[a-z0-9_-]+',args.label)
    OUT=ROOT/'data/local_debug/phase6_accuracy'/args.label
    freeze() if args.action=='freeze' else run()
