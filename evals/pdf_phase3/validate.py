"""Validate sealed Phase Three evidence; does not claim answer-accuracy acceptance."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase3'
seal=json.loads((OUT/'results_seal.json').read_text())
assert seal['development_requests']==120 and seal['held_out_executed']==0
for name,digest in seal['sha256'].items():
    path=(ROOT/name).resolve()
    assert path.is_relative_to(ROOT) and hashlib.sha256(path.read_bytes()).hexdigest()==digest,name
review=json.loads((OUT/'semantic_review.json').read_text(encoding='utf-8'))['reviews']
assert len(review)==120
for scope in ('filtered','combined'):
    rows=json.loads((OUT/f'{scope}_hybrid.json').read_text(encoding='utf-8'))
    assert len(rows)==60 and len({r['case_id'] for r in rows})==60
    byid={r['case_id']:r for r in rows}
    for r in review:
        if r['scope']==scope:
            assert r['response_sha256']==hashlib.sha256(json.dumps(byid[r['case_id']],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    assert all(r['response']['inference']['input_limits']['context_tokens']==8192 for r in rows)
controls=json.loads((OUT/'real_model_controls.json').read_text())
assert len(controls)==5 and all(r['passed'] for r in controls)
recovery=json.loads((OUT/'runtime_recovery.json').read_text())
assert recovery['passed'] and recovery['onedrive_restarted']
print('PASS: sealed source/artifacts, 120 reviewed development responses, 5 real controls, outage/recovery, OneDrive restored. Accuracy gates remain open.')
