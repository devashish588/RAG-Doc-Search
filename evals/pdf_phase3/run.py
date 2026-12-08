"""Development-only inference evaluation; never reads held-out questions."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import httpx

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'data/local_debug/phase3'
NAMES=['7th class General Science Mini Book.pdf','7th class Mathematics Mini Book.pdf',
       '7th class Mathematics Performace Checker.pdf','7th class Mathematics.pdf','worst cases, 7th science.pdf']


def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')


def ingest(client):
    assert not client.get('/v1/documents').json()['documents'],'Fresh isolated runtime required'
    records=[]
    for name in NAMES:
        with (Path(r'C:\Users\hp\OneDrive\Desktop\MiTaWa')/name).open('rb') as file:
            response=client.post('/v1/ingest',files={'file':(name,file,'application/pdf')})
        response.raise_for_status()
        records.append(dict(filename=name,document_id=response.json()['document_id']))
    start=time.monotonic()
    while time.monotonic()-start<2400:
        for record in records:
            if record.get('terminal'):continue
            try:
                response=client.get('/v1/documents/'+record['document_id'])
                response.raise_for_status()
                record['document']=response.json()['document']
                if record['document']['status'] in ('complete','failed'):
                    record['terminal']=True
                    print(record['filename'],record['document']['status'],flush=True)
            except httpx.HTTPError as exc:record.setdefault('poll_errors',[]).append(str(exc))
        save('ingestion.json',records)
        if all(r.get('terminal') for r in records):
            assert all(r['document']['status']=='complete' for r in records)
            return
        time.sleep(4)
    raise TimeoutError('Ingestion exceeded 40 minutes')


def evaluate(client,scope):
    data=ROOT/'evals/pdf_phase1/development.json'
    freeze=json.loads((ROOT/'evals/pdf_phase1/freeze.json').read_text())
    assert hashlib.sha256(data.read_bytes()).hexdigest()==freeze['development_sha256']
    cases=json.loads(data.read_text(encoding='utf-8'))
    assert len(cases)==60 and all(c['split']=='development' for c in cases)
    results=[]
    path=OUT/f'{scope}_hybrid.json'
    if path.exists():results=json.loads(path.read_text(encoding='utf-8'))
    done={r['case_id'] for r in results}
    for case in cases:
        if case['id'] in done:continue
        payload=dict(question=case['question'],retrieval_mode='hybrid',top_k_dense=5,top_k_sparse=5,top_k_fused=5,top_k_final=5)
        if scope=='filtered':payload['source']=NAMES[case['scope_document']-1]
        started=time.monotonic()
        response=client.post('/v1/ask',json=payload)
        record=dict(case_id=case['id'],scope=scope,http_status=response.status_code,
                    latency_seconds=round(time.monotonic()-started,3),response=response.json())
        results.append(record)
        save(path.name,results)
        print(scope,case['id'],response.status_code,record['response'].get('status'),record['response'].get('answer_mode'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['ingest','evaluate'])
    parser.add_argument('--scope',choices=['filtered','combined'],default='filtered')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with httpx.Client(base_url='http://127.0.0.1:9829',timeout=300) as client:
        if args.action=='ingest':ingest(client)
        else:evaluate(client,args.scope)
