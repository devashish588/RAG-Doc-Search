"""Upload supplied PDFs and retain complete terminal ingestion evidence."""
import json
import argparse
import time

import httpx

from audit_user_pdfs import SOURCE, NAMES, OUTPUT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', default='ingestion')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT / f'{args.label}.json'
    records = []
    with httpx.Client(base_url='http://127.0.0.1:9826', timeout=120) as client:
        for name in NAMES:
            started = time.monotonic()
            with (SOURCE / name).open('rb') as file:
                response = client.post('/v1/ingest', files={'file': (name, file, 'application/pdf')})
            record = {'filename': name, 'upload_http': response.status_code, 'upload': response.json(),
                      'started_monotonic': started}
            records.append(record)
            print(json.dumps({'filename': name, 'upload_http': response.status_code}), flush=True)
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            pending = False
            for record in records:
                if record.get('terminal') or record['upload_http'] != 202:
                    continue
                doc_id = record['upload']['document_id']
                response = client.get('/v1/documents/' + doc_id)
                state = response.json()
                record['document'] = state
                if state.get('document', {}).get('status') in {'complete', 'failed'}:
                    record['terminal'] = True
                    record['elapsed_seconds'] = round(time.monotonic() - record['started_monotonic'], 2)
                    print(json.dumps(record, ensure_ascii=True), flush=True)
                else:
                    pending = True
            report_path.write_text(json.dumps(records, indent=2), encoding='utf-8')
            if not pending:
                break
            time.sleep(5)
        print('Finished; evidence:', report_path, flush=True)


if __name__ == '__main__':
    main()
