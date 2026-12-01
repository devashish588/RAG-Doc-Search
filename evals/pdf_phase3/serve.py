"""Isolated local multimodal app; previous phase storage remains untouched."""
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
os.environ['DATA_DIR']=str(ROOT/'data/local_debug/phase3/runtime')
os.environ['FASTEMBED_CACHE_DIR']=str(ROOT/'data/local_debug/fastembed_cache')
os.environ['PYTHON_DOTENV_DISABLED']='1'
os.environ['LOCAL_INFERENCE_ENABLED']='true'
os.environ['LOCAL_INFERENCE_URL']='http://127.0.0.1:11435'
os.environ['LOCAL_INFERENCE_MODEL']='qwen3-vl:4b-instruct'
for key in ('LLM_API_KEY','GROQ_API_KEY','OPENROUTER_API_KEY'):os.environ[key]=''

if __name__=='__main__':
    import uvicorn
    uvicorn.run('backend.main:app',host='127.0.0.1',port=9829)
