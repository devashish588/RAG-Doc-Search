"""Offline validation and optional sealing of the completed Phase Two evidence."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase2'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def validate(seal=False,artifacts_only=False):
    baseline=read(ROOT/'data/local_debug/phase1/results_seal.json')
    for name,digest in baseline['sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    snapshot=read(OUT/'server_source_snapshot.json')
    if not artifacts_only:
        for name,digest in snapshot.items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    development={c['id'] for c in read(ROOT/'evals/pdf_phase1/development.json')}
    for name in ('filtered_dense','filtered_sparse','filtered_hybrid','filtered_hybrid_rerank','combined_hybrid'):
        rows=read(OUT/(name+'.json'))
        assert len(rows)==60 and {r['case_id'] for r in rows}==development
        assert all(r['http_status']==200 and r['citation_indexes_in_bounds'] for r in rows)
    semantics=read(OUT/'semantic_review.json')
    assert len(semantics['records'])==120
    assert all(r['case_id'] in development for r in semantics['records'])
    for stage in ('before','after'):
        result=read(OUT/f'restart_{stage}.json')
        assert len(result['records'])==5
        assert all(r['case_id'] in development for r in result['records'])
        assert result['readiness']['status']=='ready'
    assert '608 passed, 5 skipped' in (ROOT/'phase2_software_regression.log').read_text(errors='replace')
    report=ROOT/'docs/PHASE2_EXTRACTION_REPORT.md'
    assert report.is_file()
    seal_path=OUT/'results_seal.json'
    if seal:
        assert not seal_path.exists(),'Phase Two results already sealed'
        assert not artifacts_only,'Sealing requires current source verification'
        for name,digest in snapshot.items():
            target=OUT/'source_snapshot'/name
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((ROOT/name).read_bytes())
            assert hashlib.sha256(target.read_bytes()).hexdigest()==digest
        for name in ('requirements.txt','tests/test_pdf_phase2_extraction.py'):
            target=OUT/'source_snapshot'/name
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((ROOT/name).read_bytes())
        files=list((ROOT/'evals/pdf_phase2').glob('*.py'))+list(OUT.glob('*.json'))
        files += [p for p in (OUT/'source_snapshot').rglob('*') if p.is_file()]
        files += [report,ROOT/'docs/PHASE2_IMPLEMENTATION_NOTES.md',ROOT/'tests/test_pdf_phase2_extraction.py',
                  ROOT/'phase2_software_regression.log']
        for record in read(OUT/'ingestion.json'):
            manifest=Path(record['document']['extraction_summary']['manifest_path'])
            manifest_data=read(manifest)
            uploaded=Path(manifest_data['source'])
            assert hashlib.sha256(uploaded.read_bytes()).hexdigest()==manifest_data['document_sha256']
            files.append(uploaded)
            files += list(manifest.parent.glob('*.json'))+list(manifest.parent.glob('*.png'))
        digests={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        seal_path.write_text(json.dumps(dict(benchmark_requests=300,restart_development_requests=10,
            held_out_requests=0,sha256=digests),indent=2),encoding='utf-8')
    if seal_path.exists():
        for name,digest in read(seal_path)['sha256'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
        for name,digest in snapshot.items():
            assert hashlib.sha256((OUT/'source_snapshot'/name).read_bytes()).hexdigest()==digest,name
    print('PASS: Phase One seal, source snapshot, 300 benchmark requests, 120 semantic reviews, 10 restart requests, software results and Phase Two artifact hashes.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seal',action='store_true')
    parser.add_argument('--artifacts-only',action='store_true',help='Verify historical evidence after intentional backend changes in a later phase.')
    args=parser.parse_args()
    validate(args.seal,args.artifacts_only)
