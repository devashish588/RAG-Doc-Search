"""Phase Seven uses its own runtime and immutable run directories."""
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase7_evidence'
RUNTIME=OUT/'runtime'
PORT=9837


def configure(runtime=RUNTIME):
    os.environ.update(DATA_DIR=str(runtime),PYTHON_DOTENV_DISABLED='1',HF_HUB_OFFLINE='1',
        FASTEMBED_CACHE_DIR=str(ROOT/'data/local_debug/fastembed_cache'),ANONYMIZED_TELEMETRY='False',
        LOCAL_INFERENCE_ENABLED='true',LOCAL_GROUNDING_ENABLED='true',
        LOCAL_INFERENCE_URL='http://127.0.0.1:11435',LOCAL_INFERENCE_MODEL='qwen3-vl:4b-instruct',
        LOCAL_INFERENCE_GPU_LAYERS='37',LOCAL_INFERENCE_BATCH_SIZE='16')
    for name in ('LLM_API_KEY','GROQ_API_KEY','OPENROUTER_API_KEY'):os.environ[name]=''
