"""Local-only Phase 1 ingestion and development evaluation; never loads held-out answers."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/local_debug/phase1'
SOURCES = Path(r'C:\Users\hp\OneDrive\Desktop\MiTaWa')
NAMES = ['7th class General Science Mini Book.pdf', '7th class Mathematics Mini Book.pdf',
         '7th class Mathematics Performace Checker.pdf', '7th class Mathematics.pdf',
         'worst cases, 7th science.pdf']
CONFIG = {'top_k_dense': 5, 'top_k_sparse': 5, 'top_k_fused': 5, 'top_k_final': 5}


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def local_check(client):
    health = client.get('/health')
    health.raise_for_status()
    if health.json().get('answer_model') is not None:
        raise RuntimeError('External model configured; Phase 1 corpus evaluation refused.')
    return health.json()


def ingest(client, resume=False):
    local_check(client)
    if not resume and client.get('/v1/documents').json()['documents']:
        raise RuntimeError('Phase 1 ingestion requires a fresh empty runtime directory. No files deleted.')
    records = json.loads((OUT / 'ingestion.json').read_text())['documents'] if resume else []
    for name in ([] if resume else NAMES):
        start = time.monotonic()
        with (SOURCES / name).open('rb') as file:
            response = client.post('/v1/ingest', files={'file': (name, file, 'application/pdf')})
        response.raise_for_status()
        records.append({'filename': name, 'document_id': response.json()['document_id'],
                        'accepted_at': datetime.now(timezone.utc).isoformat(),
                        'upload_seconds': round(time.monotonic() - start, 3), 'start': start})
    deadline = time.monotonic() + 1500
    peak_rss = 0
    log = (ROOT / 'phase1_server.log').read_text(errors='replace')
    pid_match = re.search(r'Started server process \[(\d+)\]', log)
    process = psutil.Process(int(pid_match.group(1))) if pid_match else None
    while time.monotonic() < deadline:
        if process:
            peak_rss = max(peak_rss, process.memory_info().rss)
        pending = False
        for record in records:
            if record.get('terminal'):
                continue
            try:
                response = client.get('/v1/documents/' + record['document_id'])
                response.raise_for_status()
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                record.setdefault('poll_errors', []).append({'time': datetime.now(timezone.utc).isoformat(), 'error': str(exc)})
                pending = True
                continue
            state = response.json()['document']
            record['document'] = state
            if state['status'] in {'processing', 'indexing'} and 'processing_observed' not in record:
                record['processing_observed'] = time.monotonic()
            if state['status'] in {'complete', 'failed'}:
                record['terminal'] = True
                record['queue_inclusive_seconds'] = round(time.monotonic() - record['start'], 2)
                record['processing_observed_seconds'] = round(time.monotonic() - record.get('processing_observed', record['start']), 2)
                print(record['filename'], state['status'], state.get('chunks_indexed'), flush=True)
            else:
                pending = True
        save('ingestion.json', {'documents': records, 'sampled_peak_server_rss_mb': round(peak_rss / 2**20, 1),
                                'memory_sample_interval_seconds': 5})
        if not pending:
            save('readiness_after_ingestion.json', client.get('/readyz').json())
            return
        time.sleep(5)
    raise TimeoutError('Ingestion did not reach a terminal state within 25 minutes.')


def evaluate(client, modes, scope):
    health = local_check(client)
    dataset_path = ROOT / 'evals/pdf_phase1/development.json'
    cases = json.loads(dataset_path.read_text(encoding='utf-8'))
    if len(cases) != 60 or any(c['split'] != 'development' for c in cases):
        raise ValueError('Expected exactly 60 development cases. Held-out cases must not run in Phase 1.')
    freeze = json.loads((ROOT / 'evals/pdf_phase1/freeze.json').read_text())
    if hashlib.sha256(dataset_path.read_bytes()).hexdigest() != freeze['development_sha256']:
        raise RuntimeError('Development dataset changed after freeze.')
    versions = {}
    for package in ['fastapi', 'chromadb', 'fastembed', 'pymupdf', 'rapidocr', 'flashrank', 'numpy']:
        versions[package] = importlib.metadata.version(package)
    save('environment.json', {'python': sys.version, 'executable': sys.executable, 'packages': versions,
                             'health': health, 'config': CONFIG, 'platform': sys.platform,
                             'logical_cpus': psutil.cpu_count(), 'memory_total_gb': round(psutil.virtual_memory().total / 2**30, 2)})
    for mode in modes:
        records = []
        for index, case in enumerate(cases):
            payload = dict(CONFIG, question=case['question'], retrieval_mode=mode)
            if scope == 'filtered':
                payload['source'] = NAMES[case['scope_document'] - 1]
            started = time.monotonic()
            response = client.post('/v1/ask', json=payload)
            if response.status_code == 429:
                time.sleep(30)
                response = client.post('/v1/ask', json=payload)
            elapsed = time.monotonic() - started
            data = response.json()
            chunks = data.get('retrieved_chunks', [])
            citation_indexes = [int(n) for n in re.findall(r'\[(\d+)\]', data.get('answer', ''))]
            expected_refs = case.get('evidence', [])
            page_matches = [any(any(chunk.get('source') == NAMES[ref['document'] - 1] and
                                   chunk.get('page') == ref['page'] for ref in evidence['equivalent_refs'])
                               for chunk in chunks) for evidence in expected_refs]
            records.append({'case_id': case['id'], 'mode': mode, 'scope': scope,
                            'http_status': response.status_code, 'latency_seconds': round(elapsed, 4),
                            'all_expected_pages_retrieved': all(page_matches) if expected_refs else None,
                            'evidence_page_hits': page_matches,
                            'source_leakage': any(c.get('source') != payload.get('source') for c in chunks) if scope == 'filtered' else None,
                            'citation_indexes_in_bounds': all(1 <= n <= len(chunks) for n in citation_indexes),
                            'response': data})
            save(f'{scope}_{mode}.json', records)
            print(scope, mode, index + 1, case['id'], response.status_code, data.get('status'), flush=True)
            # Keep aggregate requests below the unchanged production rate limit.
            if elapsed < .65:
                time.sleep(.65 - elapsed)


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['ingest', 'evaluate'])
    parser.add_argument('--mode', default='dense,sparse,hybrid,hybrid_rerank')
    parser.add_argument('--scope', choices=['filtered', 'combined'], default='filtered')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--run-tag', help='Write a repeat evaluation to a new named subdirectory.')
    args = parser.parse_args()
    if args.run_tag:
        if not re.fullmatch(r'[A-Za-z0-9_-]+',args.run_tag):
            raise ValueError('Run tag must contain letters, digits, underscores or hyphens.')
        OUT=OUT/args.run_tag
    if (OUT/'results_seal.json').exists():
        raise RuntimeError('Phase 1 baseline is sealed; use --run-tag for a repeat evaluation.')
    OUT.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url='http://127.0.0.1:9827', timeout=120) as client:
        if args.action == 'ingest':
            ingest(client, args.resume)
        else:
            evaluate(client, args.mode.split(','), args.scope)


if __name__ == '__main__':
    main()
