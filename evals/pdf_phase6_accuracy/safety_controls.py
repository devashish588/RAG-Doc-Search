"""Recheck established adversarial controls without changing Phase Five evidence."""
import json
import os
import re
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
label=os.getenv('PHASE6_SAFETY_LABEL','attempt03');assert re.fullmatch('[a-z0-9_-]+',label)
OUT=ROOT/'data/local_debug/phase6_accuracy/safety_controls'/label;OUT.mkdir(parents=True,exist_ok=True)
os.environ.update(LOCAL_INFERENCE_URL='http://127.0.0.1:11435',
    LOCAL_INFERENCE_GPU_LAYERS='37',LOCAL_INFERENCE_BATCH_SIZE='16')
from evals.pdf_phase5 import controls

if __name__=='__main__':
    assert not (OUT/'real_grounding_controls.json').exists(),'Preserve previous control results'
    controls.OUT=OUT;controls.main()
    rows=json.loads((OUT/'real_grounding_controls.json').read_text())
    assert len(rows)==12 and all(r['passed']for r in rows)
