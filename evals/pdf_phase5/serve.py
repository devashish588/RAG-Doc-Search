"""Isolated Phase Five application; never reuses earlier phase databases."""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'data/local_debug/phase5'
METADATA = OUT / 'remediation' if '--remediation' in sys.argv else OUT
os.environ.update(DATA_DIR=str(OUT/'runtime_final'), PYTHON_DOTENV_DISABLED='1',
    FASTEMBED_CACHE_DIR=str(ROOT/'data/local_debug/fastembed_cache'),
    LOCAL_INFERENCE_ENABLED='true', LOCAL_GROUNDING_ENABLED='true',
    LOCAL_INFERENCE_URL='http://127.0.0.1:11435',
    LOCAL_INFERENCE_MODEL='qwen3-vl:4b-instruct', ANONYMIZED_TELEMETRY='False',
    LOCAL_INFERENCE_GPU_LAYERS='37', LOCAL_INFERENCE_BATCH_SIZE='16')
for key in ('LLM_API_KEY', 'GROQ_API_KEY', 'OPENROUTER_API_KEY'):
    os.environ[key] = ''

if __name__ == '__main__':
    METADATA.mkdir(parents=True, exist_ok=True)
    files = list((ROOT/'backend').glob('*.py')) + list((ROOT/'frontend').glob('*')) + list((ROOT/'evals/pdf_phase5').glob('*.py'))
    files += [ROOT/'requirements.txt', ROOT/'.env.example']
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}
    (METADATA/'running_source.json').write_text(json.dumps(dict(pid=os.getpid(), sha256=hashes), indent=2))
    import uvicorn
    uvicorn.run('backend.main:app', host='127.0.0.1', port=9831)
