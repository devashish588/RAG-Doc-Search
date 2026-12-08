"""Versioned diagnostics and once-only prospective local HTTP evaluations."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import re
import statistics
import time
from datetime import datetime,timezone
from pathlib import Path

import httpx

from evals.pdf_phase8_four_pdf.config import ROOT,OUT,RUNTIME,PORT,included_names,scope
from evals.pdf_phase6_accuracy.run import NAMES


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files(hashes):
    for name,digest in hashes.items():
        if sha(ROOT/name)!=digest:raise RuntimeError('Frozen evidence changed: '+name)


def running():
    value=json.loads((OUT/'running_source.json').read_text())
    verify_files(value['sha256'])
    return value


def freeze(label):
    directory=OUT/label;directory.mkdir(parents=True,exist_ok=False)
    state=running()
    files=[p for folder in ('uploads','pdf_assets') for p in (RUNTIME/folder).rglob('*') if p.is_file()]
    files += [RUNTIME/'document_registry.json',RUNTIME/'visual_index.json']
    corpus={str(p.relative_to(ROOT)):sha(p) for p in files}
    with httpx.Client(base_url='http://127.0.0.1:11435',trust_env=False,timeout=10) as client:
        model=next(m for m in client.get('/api/tags').json()['models']if m['name']=='qwen3-vl:4b-instruct')
        runtime=client.get('/api/version').json()
    value=dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),running=state,
        corpus_sha256=corpus,model=model,runtime=runtime,
        dependencies=sorted(d.metadata['Name']+'=='+d.version for d in importlib.metadata.distributions()),
        criteria=dict(minimum_full_credit=.9,maximum_unsupported=0,maximum_runtime_failures=0),
        evaluation_kind='source_frozen_prospective_four_smaller_PDFs_not_external_blind',excluded=scope()['excluded'],
        configuration=dict(context=8192,temperature=0,seed=42,gpu_layers=37,batch_size=16,
            source_runtime=str(RUNTIME),retrieval_mode='hybrid',top_k=5))
    (directory/'freeze.json').write_text(json.dumps(value,indent=2))
    print('Source/configuration frozen BEFORE authoring cases:',value['frozen_at_utc'],flush=True)


def evaluate(label,split):
    state=running()
    if split=='prospective':
        directory=OUT/label
        frozen=json.loads((directory/'freeze.json').read_text())
        assert frozen['running']['sha256']==state['sha256']
        verify_files(frozen['corpus_sha256'])
        dataset=json.loads((directory/'cases.json').read_text(encoding='utf8'))
        assert datetime.fromisoformat(dataset['authored_at_utc'])>datetime.fromisoformat(frozen['frozen_at_utc'])
        cases=dataset['cases']
        assert {NAMES[c['scope_document']-1]for c in cases}==included_names()
    else:
        directory=OUT/label/split;directory.mkdir(parents=True,exist_ok=False)
        if split=='phase7_exposed':
            path=ROOT/'data/local_debug/phase7_evidence/prospective02/cases.json'
            previous=json.loads((path.parent/'source_checks.json').read_text())
            assert sha(path)==previous['cases_sha256']
            cases=json.loads(path.read_text(encoding='utf8'))['cases']
        else:
            name='held_out' if split=='known_questions' else 'development'
            path=ROOT/f'evals/pdf_phase1/{name}.json'
            seal=json.loads((ROOT/'evals/pdf_phase1/freeze.json').read_text())
            assert sha(path)==seal[name+'_sha256']
            cases=json.loads(path.read_text(encoding='utf8'))
        cases=[c for c in cases if NAMES[c['scope_document']-1]in included_names()]
        assert cases and all(NAMES[c['scope_document']-1]in included_names()for c in cases)
    assert len({c['id']for c in cases})==len(cases)
    # Exclusive creation records a request attempt even if the first transport
    # fails. An interrupted prospective run cannot be quietly restarted.
    with (directory/'execution_started.json').open('x',encoding='utf8') as handle:
        json.dump(dict(started_at_utc=datetime.now(timezone.utc).isoformat(),split=split,
            running=state,cases_sha256=hashlib.sha256(json.dumps(cases,sort_keys=True).encode()).hexdigest()),handle,indent=2)
    summary={}
    with httpx.Client(base_url=f'http://127.0.0.1:{PORT}',timeout=240,trust_env=False) as client:
        for scope in ('filtered','combined'):
            rows=[];target=directory/f'{scope}.json';assert not target.exists()
            for case in cases:
                verify_files(state['sha256'])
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
                temporary=target.with_suffix('.tmp')
                temporary.write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf8');temporary.replace(target)
                print(split,scope,case['id'],value.get('status'),value.get('answer','').encode('ascii','backslashreplace').decode(),flush=True)
            durations=sorted(r['latency_seconds']for r in rows)
            summary[scope]=dict(count=len(rows),median_seconds=statistics.median(durations),
                p95_seconds=durations[math.ceil(.95*len(rows))-1])
    verify_files(state['sha256'])
    if split=='prospective':verify_files(frozen['corpus_sha256'])
    (directory/'execution_completed.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','evaluate'])
    parser.add_argument('--label',required=True)
    parser.add_argument('--split',choices=['development','known_questions','phase7_exposed','prospective'],default='prospective')
    args=parser.parse_args();assert re.fullmatch('[a-z0-9_-]+',args.label)
    freeze(args.label) if args.action=='freeze' else evaluate(args.label,args.split)
