"""Run the integrated app on isolated Phase Two storage with local models only."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
os.environ['DATA_DIR'] = str(ROOT/'data/local_debug/phase2/runtime')
os.environ['FASTEMBED_CACHE_DIR'] = str(ROOT/'data/local_debug/fastembed_cache')
os.environ['PYTHON_DOTENV_DISABLED'] = '1'
for key in ('LLM_API_KEY','GROQ_API_KEY','OPENROUTER_API_KEY'):
    os.environ[key] = ''

if __name__ == '__main__':
    import hashlib
    import json
    snapshot = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (ROOT/'backend').glob('*.py')}
    out = ROOT/'data/local_debug/phase2/server_source_snapshot.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    if (out.parent/'results_seal.json').exists():
        if json.loads(out.read_text(encoding='utf-8')) != snapshot:
            raise RuntimeError('Phase Two baseline is sealed for earlier backend code. Use a new phase runtime for changed code.')
    else:
        out.write_text(json.dumps(snapshot,indent=2),encoding='utf-8')
    import uvicorn
    uvicorn.run('backend.main:app',host='127.0.0.1',port=9828)
