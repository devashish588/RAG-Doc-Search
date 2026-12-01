"""Fresh upload and frozen-development evaluation; never opens held-out cases."""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from evals.pdf_phase1 import run as baseline

OUT = ROOT/'data/local_debug/phase2'


def save(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')


def ingest(client):
    baseline.local_check(client)
    if client.get('/v1/documents').json()['documents']:
        raise RuntimeError('Use fresh Phase Two storage; no existing indexes are deleted.')
    records = []
    for name in baseline.NAMES:
        with (baseline.SOURCES/name).open('rb') as file:
            response = client.post('/v1/ingest',files={'file':(name,file,'application/pdf')})
        response.raise_for_status()
        records.append(dict(filename=name,document_id=response.json()['document_id']))
        save('ingestion.json',records)
    started = time.monotonic()
    while time.monotonic()-started < 2400:
        for record in records:
            if record.get('terminal'):
                continue
            try:
                response = client.get('/v1/documents/'+record['document_id'])
                response.raise_for_status()
                record['document'] = response.json()['document']
            except httpx.HTTPError as exc:
                record.setdefault('poll_errors',[]).append(str(exc))
                continue
            if record['document']['status'] in ('complete','failed'):
                record['terminal'] = True
                record['queue_inclusive_seconds'] = round(time.monotonic()-started,2)
                print(record['filename'],record['document']['status'],record['document'].get('chunks_indexed'),flush=True)
        save('ingestion.json',records)
        if all(r.get('terminal') for r in records):
            save('readiness.json',client.get('/readyz').json())
            if any(r['document']['status'] != 'complete' for r in records):
                raise RuntimeError('One or more PDFs failed; inspect ingestion.json')
            return
        time.sleep(3)
    raise TimeoutError('Phase Two ingestion exceeded 40 minutes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['ingest','evaluate'])
    parser.add_argument('--scope',choices=['filtered','combined'],default='filtered')
    parser.add_argument('--mode',default='dense,sparse,hybrid,hybrid_rerank')
    parser.add_argument('--run-tag',help='Save a repeat evaluation separately from the sealed baseline.')
    args = parser.parse_args()
    if args.run_tag:
        if not re.fullmatch(r'[A-Za-z0-9_-]+',args.run_tag):
            raise ValueError('Run tag must contain only letters, digits, underscores or hyphens.')
        OUT=OUT/args.run_tag
    if (OUT/'results_seal.json').exists():
        raise RuntimeError('Phase Two baseline is sealed; use --run-tag for a repeat evaluation.')
    OUT.mkdir(parents=True,exist_ok=True)
    baseline.OUT = OUT
    with httpx.Client(base_url='http://127.0.0.1:9828',timeout=120) as client:
        if args.action == 'ingest':
            ingest(client)
        else:
            baseline.evaluate(client,args.mode.split(','),args.scope)
