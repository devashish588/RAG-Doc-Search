"""Phase Four app using persisted, unchanged Phase Three PDF evidence."""
import os,sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
os.environ['DATA_DIR']=str(ROOT/'data/local_debug/phase3/runtime')
os.environ['FASTEMBED_CACHE_DIR']=str(ROOT/'data/local_debug/fastembed_cache')
os.environ['PYTHON_DOTENV_DISABLED']='1';os.environ['LOCAL_INFERENCE_ENABLED']='true';os.environ['LOCAL_GROUNDING_ENABLED']='true'
os.environ['LOCAL_INFERENCE_URL']='http://127.0.0.1:11435';os.environ['LOCAL_INFERENCE_MODEL']='qwen3-vl:4b-instruct'
os.environ['ANONYMIZED_TELEMETRY']='False'
for key in ('LLM_API_KEY','GROQ_API_KEY','OPENROUTER_API_KEY'):os.environ[key]=''
if __name__=='__main__':
    out=ROOT/'data/local_debug/phase4';out.mkdir(exist_ok=True)
    files=list((ROOT/'backend').glob('*.py'))+list((ROOT/'frontend').glob('*'))+list((ROOT/'evals/pdf_phase4').glob('*.py'))+[ROOT/'requirements.txt',ROOT/'.env.example']
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}
    (out/'running_source.json').write_text(json.dumps(dict(pid=os.getpid(),sha256=hashes),indent=2))
    # Local-only instrumentation; no payloads are sent outside loopback.
    from backend import local_grounding as ground
    import threading,time
    original=ground._chat;trace_lock=threading.Lock()
    def traced(system,content,schema,images=None,budget=1000):
        start=time.monotonic()
        record=dict(stage='interrupted',input=content)
        try:
            value=original(system,content,schema,images=images,budget=budget)
            record=dict(stage='assemble' if system==ground.ASSEMBLE else 'semantic' if system==ground.JUDGE else 'visual',input=content,output=value,seconds=round(time.monotonic()-start,3))
        except Exception as exc:
            record=dict(stage='error',input=content,error=str(exc));raise
        finally:
            with trace_lock:
                with (out/'model_calls.jsonl').open('a',encoding='utf-8') as log:log.write(json.dumps(record,ensure_ascii=False)+'\n')
        return value
    ground._chat=traced
    import uvicorn
    uvicorn.run('backend.main:app',host='127.0.0.1',port=9830)
