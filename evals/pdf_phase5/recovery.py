"""Restart/persistence and real model-outage checks for project-owned processes."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path
import httpx
import psutil

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase5'
APP='http://127.0.0.1:9831'
MODEL='http://127.0.0.1:11435'

def wait_url(url):
    for _ in range(60):
        try:
            if httpx.get(url,trust_env=False,timeout=3).status_code==200:return
        except httpx.HTTPError:pass
        time.sleep(1)
    raise RuntimeError('Local service did not become ready: '+url)

def ask(client):
    start=time.monotonic()
    response=client.post(APP+'/v1/ask',json=dict(question='Why can dodder or cuscuta not perform photosynthesis?',
        source='7th class General Science Mini Book.pdf',retrieval_mode='hybrid',top_k_dense=5,top_k_sparse=5,top_k_fused=5,top_k_final=5))
    return dict(http_status=response.status_code,response=response.json(),seconds=round(time.monotonic()-start,3))

def restart():
    with httpx.Client(trust_env=False,timeout=240) as client:
        before=client.get(APP+'/v1/documents').json()['documents']
        assert len(before)==5 and all(d['status']=='complete'for d in before)
        pid=json.loads((OUT/'running_source.json').read_text())['pid']
        process=psutil.Process(pid)
        assert 'evals/pdf_phase5/serve.py' in process.cmdline()
        process.terminate();process.wait(30)
        client.post(MODEL+'/api/generate',json=dict(model='qwen3-vl:4b-instruct',keep_alive=0))
        with (OUT/'server_final.log').open('ab') as log:
            subprocess.Popen([str(ROOT/'.venv/Scripts/python.exe'),'evals/pdf_phase5/serve.py'],cwd=ROOT,
                stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
        wait_url(APP+'/health')
        after=client.get(APP+'/v1/documents').json()['documents']
        value=ask(client)
        result=dict(documents_unchanged=before==after,cold_request=value,
            passed=before==after and value['http_status']==200 and value['response']['status']=='answered' and 'leafless'in value['response']['answer'])
        (OUT/'restart_persistence.json').write_text(json.dumps(result,indent=2))
        assert result['passed']
        print('PASS: five documents persisted and a cold model request returned checked source evidence')

def model_outage():
    # Identify only the workspace's loopback runtime, never a global Ollama app.
    connection=next(c for c in psutil.net_connections('tcp') if c.status=='LISTEN' and c.laddr.port==11435)
    process=psutil.Process(connection.pid)
    private=ROOT/'data/local_debug/phase3'
    assert Path(process.exe()).resolve()==(private/'ollama/ollama.exe').resolve()
    assert process.cmdline()[-1]=='serve'
    # Windows may attach console hosts to the daemon/runner. Leave those
    # system helpers to their normal parent-exit cleanup.
    console=(Path(os.environ['SystemRoot'])/'System32/conhost.exe').resolve()
    children=[child for child in process.children(recursive=True) if Path(child.exe()).resolve()!=console]
    for child in children:
        assert Path(child.exe()).resolve().is_relative_to((private/'ollama').resolve())
    process.terminate();process.wait(20)
    for child in children:
        if child.is_running():child.terminate()
    checks=[]
    try:
        with httpx.Client(trust_env=False,timeout=240) as client:
            value=ask(client)
            checks.append(dict(check='model_unavailable',passed=value['response'].get('status')=='failed' and 'leafless'not in value['response'].get('answer',''),**value))
    finally:
        env=dict(os.environ,OLLAMA_HOST='127.0.0.1:11435',OLLAMA_MODELS=str(private/'models'),
            OLLAMA_NO_CLOUD='1',OLLAMA_NUM_PARALLEL='1',OLLAMA_MAX_LOADED_MODELS='1',
            OLLAMA_CONTEXT_LENGTH='4096',OLLAMA_FLASH_ATTENTION='1',OLLAMA_KV_CACHE_TYPE='q8_0',
            OLLAMA_LLM_LIBRARY='cuda_v12',OLLAMA_KEEP_ALIVE='1m',USERPROFILE=str(private/'runtime_profile'))
        with (OUT/'model_server.log').open('ab') as log:
            process=subprocess.Popen([str(private/'ollama/ollama.exe'),'serve'],cwd=ROOT,env=env,
                stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
        (OUT/'model_server_pid.json').write_text(json.dumps(dict(pid=process.pid)))
        wait_url(MODEL+'/api/version')
    with httpx.Client(trust_env=False,timeout=240) as client:
        value=ask(client)
        checks.append(dict(check='model_restored',passed=value['response'].get('status')=='answered' and 'leafless'in value['response'].get('answer',''),**value))
    (OUT/'outage_recovery.json').write_text(json.dumps(checks,indent=2))
    assert len(checks)==2 and all(c['passed']for c in checks)
    print('PASS: actual model outage withheld the answer and restored runtime recovered')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['restart','model-outage'])
    args=parser.parse_args()
    (restart if args.action=='restart' else model_outage)()
