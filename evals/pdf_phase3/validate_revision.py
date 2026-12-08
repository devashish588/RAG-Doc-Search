"""Validate continuation evidence; claim-grounding acceptance remains open."""
import argparse,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase3_revision'
parser=argparse.ArgumentParser();parser.add_argument('--current',action='store_true');args=parser.parse_args()
seal=json.loads((OUT/'results_seal.json').read_text())
assert seal['development_requests']==120 and seal['held_out_executed']==0
for name,digest in seal['sha256'].items():
    path=(ROOT/name).resolve();assert path.is_relative_to(ROOT)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,name
reviews=json.loads((OUT/'semantic_review.json').read_text())['reviews'];assert len(reviews)==120
for scope in ('filtered','combined'):
    rows=json.loads((OUT/f'{scope}_hybrid.json').read_text(encoding='utf-8'));assert len(rows)==60
    byid={r['case_id']:r for r in rows};assert len(byid)==60
    for review in reviews:
        if review['scope']==scope:
            assert review['response_sha256']==hashlib.sha256(json.dumps(byid[review['case_id']],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    for row in rows:
        response=row['response'];assert row['http_status']==200
        assert response['confidence'] is None and response['grounding_metrics'] is None
        for citation in response['citations']:
            assert any(c['chunk_id']==citation['chunk_id'] and c['source']==citation['source'] for c in response['retrieved_chunks'])
controls=json.loads((OUT/'real_model_controls.json').read_text());assert len(controls)==7 and all(r['passed'] for r in controls)
assert json.loads((OUT/'runtime_recovery.json').read_text())['passed']
units=json.loads((OUT/'unit_patch_checks.json').read_text());assert len(units)==4
for row in units:
    assert row['response']['status']=='answered'
    if row['case_id']=='w03':assert row['response']['inference']['calculation']['unit']=='m'
for filename,folder in [('source_hashes.json','source_snapshot_bulk'),('final_source_hashes.json','source_snapshot')]:
    for name,digest in json.loads((OUT/filename).read_text()).items():assert hashlib.sha256((OUT/folder/name).read_bytes()).hexdigest()==digest
if args.current:
    for name,digest in json.loads((OUT/'final_source_hashes.json').read_text()).items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
print('PASS: 120 reviewed requests, 4 units rechecks, 7 real controls, outage/recovery, source snapshots and evidence hashes. Strict claim grounding remains open.')
