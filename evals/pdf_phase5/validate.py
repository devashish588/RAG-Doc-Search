"""Validate the final Phase Five source/results seal and stated acceptance gates."""
import hashlib
import json
import re
import importlib.metadata as metadata
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase5'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf8'))

def main():
    seal=read(OUT/'results_seal.json')
    for name,expected in seal['sha256'].items():
        path=(ROOT/name).resolve()
        assert path.is_relative_to(ROOT.resolve())
        assert sha(path)==expected,'Changed sealed file: '+name
    freeze=read(OUT/'acceptance_freeze.json')
    installed='\n'.join(sorted({d.metadata['Name']+'=='+d.version for d in metadata.distributions()},key=str.lower))+'\n'
    assert installed==freeze['dependencies'],'Frozen package environment changed'
    for name,expected in freeze['source_sha256'].items():
        assert sha(ROOT/name)==expected,'Changed frozen source: '+name
    for name,expected in freeze['corpus_sha256'].items():
        assert sha(ROOT/name)==expected,'Changed frozen corpus asset: '+name
    assert sha(OUT/'runtime_final/document_registry.json')==freeze['registry_sha256']
    assert sha(OUT/'runtime_final/visual_index.json')==freeze['visual_index_sha256']
    counts={}
    all_latencies=[]
    unsupported=0
    for label,expected in [(seal['development_label'],60),('held_out_once',40)]:
        directory=OUT/label
        recorded=read(directory/'source_hashes.json')['sha256']
        for name,expected_hash in recorded.items():
            if name.startswith('backend') or name in ('requirements.txt','.env.example'):
                assert freeze['source_sha256'][name]==expected_hash,'Evaluated RAG backend changed: '+name
        review=read(directory/'manual_review.json')
        assert len(review)==expected*2
        assert len({(r['scope'],r['case_id'])for r in review})==expected*2
        audit=read(directory/'provenance_audit.json')
        passed=0
        for scope in ('filtered','combined'):
            path=directory/f'{scope}.json'
            rows=read(path)
            assert len(rows)==expected and len({r['case_id']for r in rows})==expected
            result=audit['scopes'][scope]
            assert result['complete'] and not result['provenance_errors']
            assert result['response_sha256']==sha(path)
            for row in rows:
                assert row['http_status']==200 and row['response']['status']!='failed'
                record=next(r for r in review if (r['scope'],r['case_id'])==(scope,row['case_id']))
                assert record['rationale']
                payload=json.dumps(row['response'],sort_keys=True,ensure_ascii=False).encode()
                assert hashlib.sha256(payload).hexdigest()==record['response_sha256']
                passed+=record['verdict']=='pass'
                unsupported+=bool(record['unsupported_assertion'])
                all_latencies.append(row['latency_seconds'])
        counts[label]=dict(passed=passed,total=expected*2)
    assert counts[seal['development_label']]['passed']==120
    assert counts['held_out_once']['passed']/80>=freeze['criteria']['min_full_credit_fraction']
    assert unsupported<=freeze['criteria']['max_unsupported_assertions']
    assert all(r['passed']for r in read(OUT/'lifecycle.json'))
    controls=read(OUT/'controls/real_grounding_controls.json')
    assert len(controls)==12 and all(r['passed']for r in controls)
    assert read(OUT/'restart_persistence.json')['passed']
    recovery=read(OUT/'outage_recovery.json')
    assert len(recovery)==2 and all(r['passed']for r in recovery)
    log=(ROOT/seal['software_log']).read_text(encoding='utf8')
    assert re.search(r'\b'+str(seal['software_passed'])+r' passed\b',log)
    assert not re.search(r'\b[1-9]\d* failed\b',log)
    values=sorted(all_latencies)
    median=values[len(values)//2]
    p95=values[min(len(values)-1,int(.95*len(values)))]
    assert median<freeze['criteria']['median_seconds_under']
    assert p95<freeze['criteria']['p95_seconds_under']
    print('PASS: frozen source/corpus, 120 development + 80 held-out reviews, provenance, software, lifecycle, controls, restart/outage and latency gates.')
    print(json.dumps(dict(counts=counts,unsupported_assertions=unsupported,median_seconds=median,p95_seconds=p95)))

if __name__=='__main__':main()
