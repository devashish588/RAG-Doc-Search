"""Frozen development-only API evaluation with versioned, resumable evidence."""
import argparse,hashlib,json,re,time
from pathlib import Path
import httpx
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase4';OUT.mkdir(exist_ok=True)
NAMES=['7th class General Science Mini Book.pdf','7th class Mathematics Mini Book.pdf','7th class Mathematics Performace Checker.pdf','7th class Mathematics.pdf','worst cases, 7th science.pdf']

def validate_resume_source(directory,running):
    """Validate provenance before writing snapshots or resuming any result file."""
    path=directory/'source_hashes.json'
    if path.exists():
        previous=json.loads(path.read_text())
        if previous.get('sha256')!=running.get('sha256'):
            raise RuntimeError('Evaluation source changed; choose a new label')
    elif any((directory/f'{scope}.json').exists() for scope in ('filtered','combined')):
        raise RuntimeError('Existing results lack source provenance; choose a new label')

def main(args):
    assert re.fullmatch(r'[a-z0-9_-]+',args.label)
    path=ROOT/'evals/pdf_phase1/development.json';freeze=json.loads((ROOT/'evals/pdf_phase1/freeze.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==freeze['development_sha256']
    cases=json.loads(path.read_text(encoding='utf-8'));assert len(cases)==60 and all(c['split']=='development' for c in cases)
    if args.ids:cases=[c for c in cases if c['id'] in args.ids]
    with httpx.Client(base_url='http://127.0.0.1:9830',timeout=240,trust_env=False) as client:
        for attempt in range(60):
            try:
                if client.get('/health').status_code==200:break
            except httpx.ConnectError:pass
            time.sleep(1)
        else:raise RuntimeError('Phase Four app did not start')
        running=json.loads((OUT/'running_source.json').read_text())
        for name,digest in running['sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,'Restart app for changed source '+name
        directory=OUT/args.label
        validate_resume_source(directory,running)
        if not args.resume and any((directory/f'{scope}.json').exists() for scope in ('filtered','combined')):
            raise RuntimeError('Choose a new label or explicitly resume unchanged source')
        snapshot=directory/'source_snapshot';snapshot.mkdir(parents=True,exist_ok=True)
        for name in running['sha256']:
            dest=snapshot/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/name).read_bytes())
        (OUT/args.label/'source_hashes.json').write_text(json.dumps(running,indent=2))
        for scope in (['filtered','combined'] if args.scope=='both' else [args.scope]):
            output=OUT/args.label/f'{scope}.json'
            if output.exists() and not args.resume:raise RuntimeError('Choose a new label or explicitly resume unchanged source')
            rows=json.loads(output.read_text(encoding='utf-8')) if output.exists() else []
            done={r['case_id'] for r in rows}
            for case in cases:
                if case['id'] in done:continue
                for name,digest in running['sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,'Source changed during evaluation'
                payload=dict(question=case['question'],retrieval_mode='hybrid',top_k_dense=5,top_k_sparse=5,top_k_fused=5,top_k_final=5)
                if scope=='filtered':payload['source']=NAMES[case['scope_document']-1]
                start=time.monotonic();response=client.post('/v1/ask',json=payload)
                record=dict(case_id=case['id'],scope=scope,request=payload,http_status=response.status_code,latency_seconds=round(time.monotonic()-start,3),response=response.json())
                rows.append(record);output.write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
                value=record['response'];print(scope,case['id'],value.get('status'),value.get('answer','').encode('ascii','backslashreplace').decode(),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--label',required=True);parser.add_argument('--scope',choices=['filtered','combined','both'],default='both');parser.add_argument('--ids',nargs='*');parser.add_argument('--resume',action='store_true');main(parser.parse_args())
