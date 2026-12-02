"""Validate the sealed local Phase Four evidence; no held-out access."""
import argparse,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main(label,current=False):
    if not re.fullmatch(r'[a-z0-9_-]+',label):raise ValueError('Invalid label')
    directory=ROOT/'data/local_debug/phase4'/label
    seal=json.loads((directory/'results_seal.json').read_text())
    for name,expected in seal['sha256'].items():
        path=(ROOT/name).resolve()
        assert path.is_relative_to(ROOT.resolve()),'Seal path outside workspace'
        assert digest(path)==expected,'Changed sealed artifact: '+name
    source=json.loads((directory/'source_hashes.json').read_text())['sha256']
    for name,expected in source.items():
        assert digest(directory/'source_snapshot'/name)==expected,'Changed source snapshot: '+name
        if current:assert digest(ROOT/name)==expected,'Current source differs: '+name
    audit=json.loads((directory/'provenance_audit.json').read_text())
    reviews=json.loads((directory/'manual_review.json').read_text(encoding='utf-8'))
    assert len(reviews)==120 and len({(r['scope'],r['case_id']) for r in reviews})==120
    for scope in ('filtered','combined'):
        path=directory/f'{scope}.json';rows=json.loads(path.read_text(encoding='utf-8'))
        assert len(rows)==60 and len({r['case_id'] for r in rows})==60
        result=audit['scopes'][scope]
        assert result['complete'] and not result['provenance_errors'] and not result['answerable_refusals']
        assert result['response_sha256']==digest(path)
        for row in rows:
            assert row['http_status']==200 and row['response']['status']!='failed'
            review=next(r for r in reviews if r['scope']==scope and r['case_id']==row['case_id'])
            assert review['verdict']=='pass' and review['rationale']
            serialized=json.dumps(row['response'],sort_keys=True,ensure_ascii=False).encode('utf-8')
            assert review['response_sha256']==hashlib.sha256(serialized).hexdigest()
    controls=json.loads((directory/'real_grounding_controls.json').read_text(encoding='utf-8'))
    assert len(controls)==12 and all(r['passed'] for r in controls)
    recovery=json.loads((directory/'outage_recovery.json').read_text())
    assert len(recovery['checks'])==2 and all(r['passed']for r in recovery['checks'])
    log=(ROOT/seal['software_log']).read_text(encoding='utf-8')
    assert re.search(r'\b'+str(seal['software_passed'])+r' passed\b',log)
    assert not re.search(r'\b[1-9]\d* failed\b',log)
    print('PASS: 120 manually reviewed development responses, exact source/image provenance, 12 controls, outage/recovery, software results and source/artifact seal.'+(' Current source matches.' if current else ''))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--label',default='development_attempt08');parser.add_argument('--current',action='store_true')
    args=parser.parse_args();main(args.label,args.current)
