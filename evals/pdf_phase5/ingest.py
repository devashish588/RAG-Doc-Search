"""Upload the five original PDFs to empty Phase Five storage and record progress."""
import hashlib
import json
import time
from pathlib import Path
import httpx

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'data/local_debug/phase5'
SOURCES = Path(r'C:\Users\hp\OneDrive\Desktop\MiTaWa')
NAMES = ['7th class General Science Mini Book.pdf', '7th class Mathematics Mini Book.pdf',
    '7th class Mathematics Performace Checker.pdf', '7th class Mathematics.pdf', 'worst cases, 7th science.pdf']

def main():
    saved = OUT/'ingestion_final.json'
    records = json.loads(saved.read_text(encoding='utf8')) if saved.exists() else []
    with httpx.Client(base_url='http://127.0.0.1:9831', timeout=180, trust_env=False) as client:
        if not records:
            assert not client.get('/v1/documents').json()['documents'], 'Fresh storage required'
        for name in ([] if records else NAMES):
            path = SOURCES/name
            with path.open('rb') as file:
                response = client.post('/v1/ingest', files={'file': (name, file, 'application/pdf')})
            response.raise_for_status()
            records.append(dict(filename=name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                upload=response.json(), progress=[]))
        start = time.monotonic()
        while time.monotonic()-start < 2400:
            try:
                response = client.get('/v1/documents')
            except httpx.TransportError as exc:
                (OUT/'poll_errors.log').open('a').write(type(exc).__name__+': '+str(exc)+'\n')
                time.sleep(5)
                continue
            if response.status_code == 429:
                time.sleep(min(30, max(1, int(response.headers.get('Retry-After','5')))))
                continue
            response.raise_for_status()
            documents = {d['document_id']: d for d in response.json()['documents']}
            for record in records:
                if record.get('terminal'):
                    continue
                doc = documents[record['upload']['document_id']]
                record['document'] = doc
                snapshot = {key: doc.get(key) for key in ('status','chunks_indexed','total_chunks','progress_pct','message')}
                if not record['progress'] or snapshot != record['progress'][-1]:
                    record['progress'].append(snapshot)
                if doc['status'] in ('complete','failed'):
                    record['terminal'] = True
                    record['seconds'] = round(time.monotonic()-start, 2)
                    print(record['filename'], doc['status'], doc['chunks_indexed'], flush=True)
            saved.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding='utf8')
            if all(r.get('terminal') for r in records):
                assert all(r['document']['status']=='complete' for r in records)
                return
            time.sleep(5)
        raise TimeoutError('Fresh upload ingestion exceeded 40 minutes')

if __name__ == '__main__':
    main()
