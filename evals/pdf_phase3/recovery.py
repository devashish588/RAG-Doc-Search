"""Real local-runtime outage/recovery check; restore the approved paused app."""
import json,subprocess,sys,time
from pathlib import Path
import httpx,psutil
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase3'
URL='http://127.0.0.1:9829'
record={}
try:
    started=time.monotonic()
    while True:
        active=[]
        for process in psutil.process_iter(['pid','cmdline','name']):
            try:
                if 'python' in (process.info['name'] or '').lower() and 'evals/pdf_phase3/pipeline.py' in (process.info['cmdline'] or [])[1:]:active.append(process.pid)
            except psutil.Error:pass
        if not active:break
        if time.monotonic()-started>1800:raise TimeoutError('Evaluation still active')
        time.sleep(5)
    for scope in ('filtered','combined'):
        rows=json.loads((OUT/f'{scope}_hybrid.json').read_text(encoding='utf-8'))
        assert len(rows)==60,'Do not disrupt incomplete benchmark'
    pid=json.loads((OUT/'model_server_pid.json').read_text())['pid']
    server=psutil.Process(pid)
    assert Path(server.exe()).resolve().is_relative_to((OUT/'ollama').resolve())
    targets=server.children(recursive=True)+[server]
    for process in targets:
        try:process.terminate()
        except psutil.NoSuchProcess:pass
    psutil.wait_procs(targets,timeout=10)
    question=dict(question='What type of root is given for Lotus in the table?',source='7th class General Science Mini Book.pdf',retrieval_mode='hybrid',top_k_dense=5,top_k_sparse=5,top_k_fused=5,top_k_final=5)
    with httpx.Client(base_url=URL,timeout=240,trust_env=False) as client:
        record['outage_health']=client.get('/health').json()
        record['outage_answer']=client.post('/v1/ask',json=question).json()
        assert record['outage_answer']['status']=='failed'
        assert record['outage_answer']['answer_mode']=='inference_failed'
        subprocess.run([sys.executable,'evals/pdf_phase3/model_runtime.py','start'],cwd=ROOT,check=True)
        record['recovered_answer']=client.post('/v1/ask',json=question).json()
        assert record['recovered_answer']['status']=='answered' and 'fibrous' in record['recovered_answer']['answer'].lower()
        record['recovered_documents']=client.get('/v1/documents').json()
        assert len(record['recovered_documents']['documents'])==5
    subprocess.run([sys.executable,'evals/pdf_phase3/probe.py'],cwd=ROOT,check=True)
    record['passed']=True
finally:
    restart=json.loads((OUT/'onedrive_restart.json').read_text())
    for app in restart:
        exe=Path(app['exe'])
        assert exe.name.lower()=='onedrive.exe' and 'Microsoft OneDrive' in str(exe)
        running=any((p.info['name'] or '').lower()=='onedrive.exe' for p in psutil.process_iter(['name']))
        if not running:
            subprocess.Popen([str(exe)],creationflags=subprocess.CREATE_NO_WINDOW)
    time.sleep(3)
    record['onedrive_restarted']=any((p.info['name'] or '').lower()=='onedrive.exe' for p in psutil.process_iter(['name']))
    (OUT/'runtime_recovery.json').write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Recovery result:',record.get('passed',False),'OneDrive restarted:',record['onedrive_restarted'],flush=True)
