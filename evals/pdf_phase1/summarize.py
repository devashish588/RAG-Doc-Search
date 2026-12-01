"""Summarise executed Phase 1 results, verified semantic reviews and provenance."""
import hashlib
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).parent
OUT=ROOT/'data/local_debug/phase1'


def percentile(values, p):
    values=sorted(values)
    return round(values[max(0,math.ceil(p*len(values))-1)],4)


def main():
    cases={c['id']:c for c in json.loads((HERE/'development.json').read_text(encoding='utf-8'))}
    datasets={}
    for name in ['filtered_dense','filtered_sparse','filtered_hybrid','filtered_hybrid_rerank','combined_hybrid']:
        data=json.loads((OUT/f'{name}.json').read_text(encoding='utf-8'))
        assert len(data)==60 and {r['case_id'] for r in data}==set(cases),name
        positives=[r for r in data if cases[r['case_id']]['answerable']]
        page_hits=sum(bool(r['all_expected_pages_retrieved']) for r in positives)
        refs_hit=sum(sum(r['evidence_page_hits']) for r in positives)
        refs_total=sum(len(r['evidence_page_hits']) for r in positives)
        times=[r['latency_seconds'] for r in data]
        meta={'requests':len(data),'http_statuses':dict(Counter(r['http_status'] for r in data)),
              'answerable_cases':len(positives),'all_nominated_pages_retrieved':page_hits,
              'individual_page_refs_hit':refs_hit,'individual_page_refs_total':refs_total,
              'citation_bound_failures':sum(not r['citation_indexes_in_bounds'] for r in data),
              'source_leakage':sum(bool(r['source_leakage']) for r in data) if name.startswith('filtered') else None,
              'latency_median_seconds':percentile(times,.5),'latency_p95_seconds':percentile(times,.95),
              'semantic_review':'not_performed_for_this_mode'}
        invalid_citations=[]
        manifest=json.loads((OUT/'corpus_manifest.json').read_text(encoding='utf-8'))
        lengths={d['filename']:d['page_count'] for d in manifest}
        for r in data:
            for citation in r['response'].get('citations',[]):
                source=citation.get('source');page=citation.get('page')
                if source not in lengths or not isinstance(page,int) or not 1<=page<=lengths[source]:
                    invalid_citations.append({'id':r['case_id'],'citation':citation})
        meta['unresolvable_structured_citations']=invalid_citations
        if name in ['filtered_hybrid','combined_hybrid']:
            reviews=json.loads((OUT/f'{name}_review.json').read_text(encoding='utf-8'))
            by_id={r['case_id']:r for r in data}
            for review in reviews:
                response=by_id[review['case_id']]['response']
                assert review['response_sha256']==hashlib.sha256(json.dumps(response,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            meta['semantic_review']='Assistant source-based review; original renders, actual cited context and independent gold arithmetic. No external LLM judge.'
            meta['outcomes']=dict(Counter(r['outcome'] for r in reviews))
            meta['answerable_fully_correct']=sum(r['outcome']=='correct' and cases[r['case_id']]['answerable'] for r in reviews)
            meta['answerable_partial']=sum(r['outcome']=='partial' and cases[r['case_id']]['answerable'] for r in reviews)
            meta['unanswerable_correct_refusals']=sum(r['outcome']=='correct' and not cases[r['case_id']]['answerable'] for r in reviews)
            meta['unanswerable_cases']=sum(not c['answerable'] for c in cases.values())
            meta['high_confidence_incorrect']=sum(r['high_confidence_incorrect'] for r in reviews)
            meta['false_refusals']=sum(cases[r['case_id']]['answerable'] and r['response'].get('status')=='insufficient_context' for r in data)
            meta['reviewed_assertion_units']=dict(Counter(c['original_pdf_review'] for r in reviews for c in r['claim_reviews']))
            meta['literal_cited_context_matches']=sum(c['literal_context_match'] for r in reviews for c in r['claim_reviews'])
            meta['by_category']={kind:{'cases':sum(c['category']==kind for c in cases.values()),
                **dict(Counter(r['outcome'] for r in reviews if cases[r['case_id']]['category']==kind))}
                for kind in ['text','table','math','visual','multi_passage','unanswerable']}
        datasets[name]=meta
    # Derive processing durations from server events rather than delayed polling.
    events={}
    for line in (ROOT/'phase1_server.log').read_text(errors='replace').splitlines():
        match=re.match(r'(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) .*? (document_received|ingestion_completed|ingestion_failed): document_id=(\w+)',line)
        if match:
            events.setdefault(match[3],{})[match[2]]=datetime.strptime(match[1],'%Y-%m-%d %H:%M:%S,%f')
    ingestion=json.loads((OUT/'ingestion.json').read_text(encoding='utf-8'))
    for doc in ingestion['documents']:
        e=events.get(doc['document_id'],{})
        if 'document_received' in e and 'ingestion_completed' in e:
            doc['server_event_processing_seconds']=round((e['ingestion_completed']-e['document_received']).total_seconds(),3)
    (OUT/'ingestion_with_event_timings.json').write_text(json.dumps(ingestion,indent=2,ensure_ascii=False),encoding='utf-8')
    (OUT/'metrics.json').write_text(json.dumps(datasets,indent=2),encoding='utf-8')
    print(json.dumps(datasets,indent=2))


if __name__=='__main__':
    main()
