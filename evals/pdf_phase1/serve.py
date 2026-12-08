"""Launch an unchanged production app with isolated storage and no remote LLM."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ['DATA_DIR'] = str(ROOT / 'data/local_debug/phase1/runtime')
os.environ['FASTEMBED_CACHE_DIR'] = str(ROOT / 'data/local_debug/fastembed_cache')
for key in ('LLM_API_KEY', 'GROQ_API_KEY', 'OPENROUTER_API_KEY'):
    os.environ[key] = ''
os.environ['PYTHON_DOTENV_DISABLED'] = '1'

if __name__ == '__main__':
    import uvicorn
    uvicorn.run('backend.main:app', host='127.0.0.1', port=9827)
