"""Continued development evaluation; keeps the prior sealed results intact."""
import argparse,hashlib,json,subprocess,sys,time
from pathlib import Path
import httpx
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from evals.pdf_phase3 import run as baseline
OUT=ROOT/'data/local_debug/phase3_revision'
OUT.mkdir(exist_ok=True)
TARGETS=set('s01 s02 s03 s05 m04 m05 i04 b02 b06 b07 w01 w02 d44 d50 d51 d53 d55'.split())
def main(focused):
    cases_path=ROOT/'evals/pdf_phase1/development.json'
    freeze=json.loads((ROOT/'evals/pdf_phase1/freeze.json').read_text())
    assert hashlib.sha256(cases_path.read_bytes()).hexdigest()==freeze['development_sha256']
    cases=json.loads(cases_path.read_text(encoding='utf-8'))
    assert len(cases)==60 and all(c['split']=='development' for c in cases)
    source={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'backend').glob('*.py')}
    (OUT/'source_hashes.json').write_text(json.dumps(source,indent=2))
    with httpx.Client(base_url='http://127.0.0.1:9829',timeout=240,trust_env=False) as client:
        for attempt in range(60):
            try:
                if client.get('/health').status_code==200:break
            except httpx.ConnectError:pass
            time.sleep(1)
        else:raise RuntimeError('App startup did not complete')
        for scope in ('filtered','combined'):
            path=OUT/(('focused_' if focused else '')+scope+'_hybrid.json')
            rows=[]
            for case in cases:
                if focused and case['id'] not in TARGETS:continue
                payload=dict(question=case['question'],retrieval_mode='hybrid',top_k_dense=5,top_k_sparse=5,top_k_fused=5,top_k_final=5)
                if scope=='filtered':payload['source']=baseline.NAMES[case['scope_document']-1]
                start=time.monotonic();response=client.post('/v1/ask',json=payload)
                record=dict(case_id=case['id'],scope=scope,http_status=response.status_code,latency_seconds=round(time.monotonic()-start,3),response=response.json())
                rows.append(record);path.write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
                print(scope,case['id'],record['response'].get('status'),record['response'].get('answer','').encode('ascii','backslashreplace').decode(),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--focused',action='store_true');args=parser.parse_args();main(args.focused)
