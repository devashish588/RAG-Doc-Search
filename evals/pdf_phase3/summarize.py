"""Audit response contracts; accuracy requires separate source-based review."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase3'

def main():
    summary={}
    for scope in ('filtered','combined'):
        path=OUT/f'{scope}_hybrid.json'
        if not path.exists():continue
        rows=json.loads(path.read_text(encoding='utf-8'))
        errors=[]
        for row in rows:
            response=row['response'];chunks=response.get('retrieved_chunks',[])
            if row['http_status']!=200:errors.append([row['case_id'],'HTTP failure'])
            for citation in response.get('citations',[]):
                if not any(c['chunk_id']==citation['chunk_id'] and c['source']==citation['source'] for c in chunks):
                    errors.append([row['case_id'],'citation outside visible context'])
            if response.get('inference') and (response.get('confidence') is not None or response.get('grounding_metrics') is not None):
                errors.append([row['case_id'],'unverified local answer has legacy confidence'])
        latencies=sorted(r['latency_seconds'] for r in rows)
        summary[scope]=dict(count=len(rows),statuses=dict(Counter(r['response'].get('status') for r in rows)),
            modes=dict(Counter(r['response'].get('answer_mode') for r in rows)),contract_errors=errors,
            median_seconds=latencies[len(latencies)//2],p95_seconds=latencies[min(len(latencies)-1,int(len(latencies)*.95))],
            response_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),semantic_accuracy='not_automatically_scored')
    (OUT/'contract_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
