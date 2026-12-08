"""Compare development retrieval/contracts without mistaking page hits for QA accuracy."""
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'data/local_debug/phase2'
BASE = ROOT/'data/local_debug/phase1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    cases = {c['id']:c for c in read(ROOT/'evals/pdf_phase1/development.json')}
    source_snapshot = read(OUT/'server_source_snapshot.json')
    assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in source_snapshot.items())
    summaries, reviewed, request_count, metadata_count = [],[],0,0
    lengths={d['filename']:d['page_count'] for d in read(BASE/'corpus_manifest.json')}
    for name in ['filtered_dense','filtered_sparse','filtered_hybrid','filtered_hybrid_rerank','combined_hybrid']:
        now,before = read(OUT/(name+'.json')),read(BASE/(name+'.json'))
        assert len(now)==60 and {r['case_id'] for r in now}==set(cases)
        assert all(r['http_status']==200 and r['citation_indexes_in_bounds'] for r in now)
        assert not any(r['source_leakage'] for r in now if r['scope']=='filtered')
        for row in now:
            request_count += 1
            chunks = row['response'].get('retrieved_chunks',[])
            for chunk in chunks:
                meta = chunk['metadata']
                assert meta['extraction_version']==2
                assert meta['document_id'] and meta['document_sha256']
                assert Path(meta['page_asset']).is_file() and Path(meta['evidence_path']).is_file()
                assert len(json.loads(meta['region_bbox']))==4
                if meta.get('content_type')=='table':
                    assert json.loads(meta['table_cells'])
                metadata_count += 1
            if name.endswith('hybrid'):
                expected = cases[row['case_id']]
                old = next(r for r in before if r['case_id']==row['case_id'])
                normalize = lambda value:' '.join(re.sub(r'\[\d+\]','',value).split())
                reviewed.append(dict(case_id=row['case_id'],scope=row['scope'],question=expected['question'],
                    expected=expected['expected_answer'],status=row['response']['status'],answer=row['response']['answer'],
                    unchanged_answer=normalize(row['response']['answer'])==normalize(old['response']['answer']),
                    baseline_status=old['response']['status'],baseline_answer=old['response']['answer']))
        times=sorted(r['latency_seconds'] for r in now)
        summaries.append(dict(run=name,requests=len(now),http_200=sum(r['http_status']==200 for r in now),
            baseline_all_pages=sum(r['all_expected_pages_retrieved'] is True for r in before),
            phase2_all_pages=sum(r['all_expected_pages_retrieved'] is True for r in now),answerable_cases=50,
            lost_page_coverage_cases=[r['case_id'] for r in now if r['all_expected_pages_retrieved'] is False
                and next(b for b in before if b['case_id']==r['case_id'])['all_expected_pages_retrieved'] is True],
            median_seconds=(times[29]+times[30])/2,p95_seconds=times[math.ceil(len(times)*.95)-1],
            failed_answer_statuses=sum(r['response'].get('status')=='failed' for r in now),
            unresolvable_structured_citations=sum(c.get('source') not in lengths or not isinstance(c.get('page'),int)
                or not 1<=c['page']<=lengths.get(c.get('source'),0)
                for r in now for c in r['response'].get('citations',[])),
            invalid_citation_indexes=sum(not r['citation_indexes_in_bounds'] for r in now)))
    assert request_count==300
    summary=dict(runs=summaries,development_requests=request_count,held_out_requests=0,
                 returned_chunks_with_valid_provenance=metadata_count,server_source_snapshot_verified=True)
    (OUT/'comparison.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (OUT/'answers_for_review.json').write_text(json.dumps(reviewed,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
