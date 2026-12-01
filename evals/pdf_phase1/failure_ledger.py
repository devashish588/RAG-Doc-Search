"""Build a reproduction-ready ledger from reviewed, executed failures."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).parent
OUT=ROOT/'data/local_debug/phase1'


def classify(case, review):
    id=case['id']
    if not case['answerable']:
        return 'P1-07','high','abstention / answer relevance','backend/retrieval.py; backend/api_v1.py','Phase 6', 'An answered response supplies no requested missing fact. Fallback overlap selection and evidence-support confidence do not establish answerability.'
    if case['category']=='visual':
        return 'P1-01','high','visual extraction / generation','backend/pdf_extraction.py; backend/llm.py','Phase 2 and Phase 3','Page text/assets are present but visual interpretation is explicitly unavailable; the message path has no tested visual inference model.'
    if id=='i06':
        return 'P1-04','high','mathematical extraction','backend/pdf_extraction.py','Phase 2','The original Value cell is 81/2401; extracted context flattens numerator and denominator into separate adjacent numbers. Subsequent refusal is observed; the full causal contribution of extraction versus answer selection is not isolated.'
    if id in {'d45','d46','i05'}:
        return 'P1-05','high','table selection / answer relevance','backend/retrieval.py; backend/pdf_extraction.py','Phase 2 and Phase 4','The nominated page is insufficient as a retrieval-quality check. Returned answers select other rows or refuse. Header/row representation and fallback ranking require separate diagnosis.'
    if case['category']=='multi_passage':
        return 'P1-06','high','multi-passage synthesis','backend/retrieval.py','Phase 4 and Phase 5','The response omits or fails to combine required premises; the current local route selects excerpts rather than performing synthesis.'
    if review['scope']=='combined' and id=='m05':
        return 'P1-08','high','combined-corpus retrieval / entity binding','backend/retrieval_hybrid.py; backend/retrieval.py','Phase 4','The identical question is correct with source filtering and incorrect in the combined corpus. Candidate context changes; the exact ranking cause is not yet isolated.'
    return 'P1-02','high','question relevance / generation','backend/retrieval.py','Phase 3 and Phase 5','Fallback uses token-overlap sentence selection. It can copy a true but non-answering statement, repeat an exercise question, or omit the requested entity/value. Claim-source agreement alone does not validate the answer.'


def main():
    cases={c['id']:c for c in json.loads((HERE/'development.json').read_text(encoding='utf-8'))}
    ledger=[]
    for scope in ('filtered','combined'):
        results={r['case_id']:r for r in json.loads((OUT/f'{scope}_hybrid.json').read_text(encoding='utf-8'))}
        reviews=json.loads((OUT/f'{scope}_hybrid_review.json').read_text(encoding='utf-8'))
        for review in reviews:
            if review['outcome']=='correct':
                continue
            case=cases[review['case_id']];result=results[case['id']]
            group,severity,stage,owner,phase,mechanism=classify(case,review)
            ledger.append({'failure_id':f"{scope}-{case['id']}",'group':group,'severity':severity,
                           'case_id':case['id'],'scope':scope,'category':case['category'],'question':case['question'],
                           'expected':case['expected_answer'],'actual':result['response'].get('answer'),
                           'status':result['response'].get('status'),'confidence':result['response'].get('confidence'),
                           'review_outcome':review['outcome'],'review_rationale':review['rationale'],
                           'high_confidence_incorrect':review['high_confidence_incorrect'],
                           'nominated_pages_retrieved':result['all_expected_pages_retrieved'],
                           'source_evidence':case['evidence'],'missing_fact_rationale':case['unanswerable_rationale'],
                           'observed_stage':stage,'owner_to_investigate':owner,'recommended_phase':phase,
                           'confirmed_mechanism_or_uncertainty':mechanism,
                           'causal_status':'Observed failure with bounded owner-level mechanism; not a claim of fully isolated root cause.',
                           'raw_result_file':f'{scope}_hybrid.json'})
    (OUT/'failure_ledger.json').write_text(json.dumps(ledger,indent=2,ensure_ascii=False),encoding='utf-8')
    lines=['# Phase 1 case-level failure ledger','',
           'Every row links an executed case to its checked expected answer. Partial answers remain failures for full-credit acceptance. See failure_ledger.json for full outputs, confidence, source coordinates and diagnosis limits.','',
           '| Case | Scope | Outcome | Stage | Recommended phase |',
           '|---|---|---|---|---|']
    lines += [f"| {x['case_id']} | {x['scope']} | {x['review_outcome']} | {x['observed_stage']} | {x['recommended_phase']} |" for x in ledger]
    (OUT/'FAILURE_LEDGER.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Reproducible failure/partial entries:',len(ledger))


if __name__=='__main__':
    main()
