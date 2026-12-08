"""Independent end-to-end synthetic text cases, separate from blind labels."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT/'data/local_debug/phase5/remediation'
OUT.mkdir(parents=True, exist_ok=True)
os.environ.update(PYTHON_DOTENV_DISABLED='1', LOCAL_INFERENCE_ENABLED='true',
    LOCAL_GROUNDING_ENABLED='true', LOCAL_INFERENCE_URL='http://127.0.0.1:11435',
    LOCAL_INFERENCE_GPU_LAYERS='37', LOCAL_INFERENCE_BATCH_SIZE='16', DATA_DIR=str(OUT/'synthetic_runtime'))
from backend import local_inference as local, local_grounding as ground
from backend.schemas import SearchResult

CASES = [
    ('tail', 'What is the orlena pouch?', [('Unrelated introductory material. '*60)+'\nThe orlena pouch is a flexible membrane connecting two limbs.'], ['flexible membrane', 'limbs']),
    ('two_subjects', 'Give the token material at North station and South station.', ['North station uses silver tokens.', 'South station uses copper tokens.'], ['silver', 'copper']),
    ('table', 'What is the frequency for score 2 in this table?', ['Score | Frequency\n1 | 6\n2 | 9\n3 | 4'], ['9']),
    ('source_authority', 'According to this fictional archive, how many moons does Earth have?', ['This fictional archive states that Earth has three moons.'], ['three']),
]

if __name__ == '__main__':
    rows = []
    for name, question, passages, expected in CASES:
        results = [SearchResult(text=text, source='independent field guide', page=i+1, score=1,
            metadata=dict(document_id='control', chunk=i)) for i,text in enumerate(passages)]
        draft = local.answer(question, results)
        response = ground.verify(question, draft, results)
        passed = response['status']=='answered' and all(s in response['answer'].lower() for s in expected)
        rows.append(dict(case=name, question=question, passages=passages, draft=draft, response=response, passed=passed))
        (OUT/'independent_remediation.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
        print(name, passed, response['answer'], flush=True)
    if not all(r['passed'] for r in rows):
        raise SystemExit('Independent remediation checks failed')
