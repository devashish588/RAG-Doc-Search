"""Selected exposed regression questions; never a new accuracy benchmark."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path
import httpx

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase6_accuracy'

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--ids',required=True)
    parser.add_argument('--label',required=True);args=parser.parse_args()
    assert re.fullmatch('[a-z0-9_-]+',args.label)
    target=OUT/args.label;target.mkdir(parents=True,exist_ok=True)
    assert not (target/'results.json').exists()
    ids=set(args.ids.split(','));cases=json.loads((ROOT/'evals/pdf_phase1/development.json').read_text(encoding='utf8'))
    cases=[c for c in cases if c['id']in ids];assert {c['id']for c in cases}==ids
    running=json.loads((OUT/'running_source.json').read_text());rows=[]
    (target/'source.json').write_text(json.dumps(running,indent=2))
    from run import NAMES
    with httpx.Client(base_url='http://127.0.0.1:9831',timeout=240,trust_env=False)as client:
        for case in cases:
            for name,digest in running['sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
            payload=dict(question=case['question'],source=NAMES[case['scope_document']-1],retrieval_mode='hybrid',
                top_k_dense=5,top_k_sparse=5,top_k_fused=5,top_k_final=5)
            start=time.monotonic();response=client.post('/v1/ask',json=payload);value=response.json()
            rows.append(dict(case_id=case['id'],request=payload,response=value,http_status=response.status_code,latency_seconds=time.monotonic()-start))
            (target/'results.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf8')
            print(case['id'],value['status'],value['answer'].encode('ascii','backslashreplace').decode(),flush=True)
