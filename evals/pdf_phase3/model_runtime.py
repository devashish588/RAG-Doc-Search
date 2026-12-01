"""Launch a project-private Ollama service and download the pinned local model."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase3'
URL='http://127.0.0.1:11435'
MODEL='qwen3-vl:4b-instruct'


def start():
    try:
        response=httpx.get(URL+'/api/version',timeout=2,trust_env=False)
        if response.status_code==200:
            print('Local runtime is already available:',response.json(),flush=True)
            return
    except httpx.HTTPError:pass
    env=dict(os.environ,OLLAMA_HOST='127.0.0.1:11435',OLLAMA_MODELS=str(OUT/'models'),
        OLLAMA_NO_CLOUD='1',OLLAMA_NUM_PARALLEL='1',OLLAMA_MAX_LOADED_MODELS='1',
        OLLAMA_CONTEXT_LENGTH='4096',OLLAMA_FLASH_ATTENTION='1',OLLAMA_KV_CACHE_TYPE='q8_0',
        OLLAMA_LLM_LIBRARY='cuda_v12',
        OLLAMA_KEEP_ALIVE='30m')
    # Child-only profile keeps runtime identity files out of the user's profile.
    profile=OUT/'runtime_profile'
    profile.mkdir(exist_ok=True)
    env['USERPROFILE']=str(profile)
    with (ROOT/'phase3_model_server.log').open('ab') as log:
        process=subprocess.Popen([str(OUT/'ollama/ollama.exe'),'serve'],cwd=ROOT,env=env,
            stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
    (OUT/'model_server_pid.json').write_text(json.dumps({'pid':process.pid,'endpoint':URL,'model':MODEL},indent=2))
    for _ in range(60):
        try:
            response=httpx.get(URL+'/api/version',timeout=2,trust_env=False)
            response.raise_for_status()
            print('Local runtime',response.json(),flush=True)
            return
        except httpx.HTTPError:time.sleep(1)
    raise RuntimeError('Local model runtime did not become ready')


def pull():
    last=-1
    with httpx.stream('POST',URL+'/api/pull',json={'name':MODEL,'stream':True},timeout=300,trust_env=False) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:continue
            value=json.loads(line)
            if value.get('error'):raise RuntimeError(value['error'])
            completed=value.get('completed',0)
            bucket=completed//(100*2**20)
            if bucket!=last or not value.get('total'):
                print(value.get('status'),round(completed/2**20),'MB',flush=True)
                last=bucket
    show=httpx.post(URL+'/api/show',json={'model':MODEL},timeout=30,trust_env=False).json()
    (OUT/'model_metadata.json').write_text(json.dumps(show,indent=2),encoding='utf-8')
    tags=httpx.get(URL+'/api/tags',trust_env=False).json()
    (OUT/'installed_models.json').write_text(json.dumps(tags,indent=2),encoding='utf-8')
    print('Installed local model',MODEL,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='start':start()
    elif sys.argv[1]=='pull':pull()
