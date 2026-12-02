"""Post-remediation diagnostics on previously exposed questions, NEVER blind accuracy."""
import hashlib
import json
import time
from pathlib import Path
import httpx

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'data/local_debug/phase5'
OUT=BASE/'remediation/known_set_diagnostics'

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    running=json.loads((BASE/'remediation/running_source.json').read_text())
    def check():
        for name,digest in running['sha256'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    check()
    (OUT/'provenance.json').write_text(json.dumps(dict(evaluation_kind='known_set_diagnostics_not_blind',running=running),indent=2))
    with httpx.Client(base_url='http://127.0.0.1:9831',timeout=240,trust_env=False) as client:
        for scope in ('filtered','combined'):
            target=OUT/f'{scope}.json'
            assert not target.exists(),'Use a separate versioned directory for another diagnostic run'
            rows=[]
            for old in json.loads((BASE/f'held_out_once/{scope}.json').read_text(encoding='utf8')):
                check();start=time.monotonic()
                try:
                    response=client.post('/v1/ask',json=old['request'])
                    code,value=response.status_code,response.json()
                except (httpx.HTTPError,ValueError) as exc:
                    code,value=0,dict(status='failed',answer=str(exc))
                rows.append(dict(case_id=old['case_id'],scope=scope,request=old['request'],http_status=code,
                    latency_seconds=round(time.monotonic()-start,3),response=value))
                target.write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf8')
                print(scope,old['case_id'],value.get('status'),value.get('answer','').encode('ascii','backslashreplace').decode(),flush=True)
