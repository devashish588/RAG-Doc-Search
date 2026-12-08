"""Run independent controls without modifying the original blind evidence."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'data/local_debug/phase5/remediation/controls'
OUT.mkdir(parents=True, exist_ok=True)
os.environ.update(LOCAL_INFERENCE_URL='http://127.0.0.1:11435',
    LOCAL_INFERENCE_GPU_LAYERS='37', LOCAL_INFERENCE_BATCH_SIZE='16')
from evals.pdf_phase5 import controls

if __name__ == '__main__':
    controls.OUT = OUT
    controls.main()
    rows = json.loads((OUT/'real_grounding_controls.json').read_text())
    if not all(row['passed'] for row in rows):
        raise SystemExit('Independent grounding controls failed')
