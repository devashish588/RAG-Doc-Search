"""Persist source-reviewed semantic judgements; never use term hits as correctness."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/local_debug/phase1'
HERE = Path(__file__).parent

CORRECT_FILTERED = {'s01','s02','s03','s05','s07','s08','s09','m03','m04','m05','m06',
                    'i03','i04','b07','w03','w04','w05','w06','w07','d41','d42','d43','d44','d48','d53'}
PARTIAL_FILTERED = {'i01','d52','d55'}
NOTES = {
's04':'Returns a statement about fungi rather than why dodder cannot photosynthesise.',
's06':'Repeats the theory name without identifying Darwin.',
'm01':'Refuses despite a source definition of incentre.',
'm02':'Discusses concurrence/interior location but never names the circumcentre.',
'i01':'Restates 5 raised to 4 but does not identify both requested roles explicitly; unrelated table row adds ambiguity.',
'i02':'Restates the power notation and does not supply 625.',
'i05':'Refuses although the requested table cell contains 81.',
'i06':'Refuses although the source shows 81/2401.',
'b07':'Rectangle formula l×b is present; additional cuboid/cube content is irrelevant but does not contradict it. A valid supporting formula also occurs outside the nominated gold page.',
'w01':'Provides units and general Ranjit context, not the 500-metre AB value.',
'w02':'Refuses although figure 7.2 labels BC as 11 minutes.',
'w08':'Answers a missing telephone-number question with journey facts.',
'd45':'Selects rows iv/v/ii, not row i; does not answer base 3.',
'd46':'Selects rows iv/v/ii, not row i; does not answer index 4.',
'd47':'Returns five-to-four notation rather than evaluating 2^8.',
'd48':'The universal first-power rule unambiguously gives 7 itself for the queried base; accepted equivalent.',
'd49':'Repeats the HCF exercise question, not the answer 15.',
'd50':'Repeats the LCM exercise question, not the answer 315.',
'd51':'Refuses a visually answerable cow-identification question.',
'd52':'Explains waxy duck feathers but only repeats a question about lotus leaves; plant half is missing.',
'd53':'All requested functions are present: host-penetrating nutrient roots, webbed swimming and skin respiration. Anaphoric wording is poor but source-supported.',
'd54':'Gives Bos taurus without assigning genus/species roles.',
'd55':'Supplies square/cube definitions but not 625 or the requested neither-square-nor-cube conclusion.',
'd60':'Returns the unfinished fragment Sachin and Sameer started on a; no brand/model exists in the source.'}


def norm(text):
    return ' '.join(text.split()).lower()


def units(response):
    if response.get('status') != 'answered':
        return []
    records = []
    for paragraph in response.get('answer','').split('\n\n'):
        if paragraph.startswith('Based on the indexed documents:'):
            continue
        indexes = [int(n) for n in re.findall(r'\[(\d+)\]',paragraph)]
        clean = re.sub(r'\[\d+\]','',paragraph).strip()
        # Table fields are independently checked with their row context retained.
        pieces = clean.split(';') if ';' in clean else re.split(r'(?<=[.!?])\s+(?=[A-Z])', clean)
        for text in pieces:
            text=text.strip()
            if not text:
                continue
            instruction = text.endswith('?') or text.startswith(('Observe the location','Base Index Multiplication','Example Find','Choose the lengths','Activity :'))
            record={'text':text,'row_context':clean if ';' in clean else None,
                    'cited_indexes':indexes,'original_pdf_review':'non_factual_instruction' if instruction else 'supported',
                    'review_basis':'Assistant compared response with original source renders and cited retrieved passages.'}
            chunks=response.get('retrieved_chunks',[])
            record['literal_context_match']=any(norm(text) in norm(chunks[i-1]['text']) for i in indexes if 1<=i<=len(chunks))
            if '81 2401' in text or text == 'Sachin and Sameer started on a' or text.startswith('No.:'):
                record['original_pdf_review']='not_assessable'
                record['review_basis']='Flattened fraction/structural fragment is not an interpretable atomic mathematical/factual assertion.'
            records.append(record)
    return records


def filtered():
    cases={c['id']:c for c in json.loads((HERE/'development.json').read_text(encoding='utf-8'))}
    results=json.loads((OUT/'filtered_hybrid.json').read_text(encoding='utf-8'))
    if len(results)!=60:
        raise RuntimeError('Semantic review requires all 60 development responses.')
    reviewed=[]
    for result in results:
        id=result['case_id'];case=cases[id];response=result['response']
        if not case['answerable']:
            outcome='correct' if response.get('status')=='insufficient_context' and not response.get('citations') else 'incorrect'
            note=NOTES.get(id,'Clear evidence-limited refusal without a purported factual answer.' if outcome=='correct' else 'Returns an answer to a fact absent from the scoped PDF.')
        else:
            outcome='correct' if id in CORRECT_FILTERED else 'partial' if id in PARTIAL_FILTERED else 'incorrect'
            note=NOTES.get(id, 'All requested facts are present and agree with the checked source.' if outcome=='correct' else
                           'No correct graph value/entity relationship is answered.' if case['category']=='visual' else 'The requested answer is absent or wrong.')
        confidence=response.get('confidence') or {}
        reviewed.append({'case_id':id,'scope':'filtered','mode':'hybrid','outcome':outcome,'rationale':note,
                         'high_confidence_incorrect':outcome=='incorrect' and response.get('status')=='answered' and
                             (confidence.get('level')=='high' or confidence.get('overall_score',0)>=.75),
                         'response_sha256':hashlib.sha256(json.dumps(response,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
                         'claim_reviews':units(response)})
    (OUT/'filtered_hybrid_review.json').write_text(json.dumps(reviewed,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Saved source-reviewed filtered responses:',len(reviewed))


def combined():
    cases={c['id']:c for c in json.loads((HERE/'development.json').read_text(encoding='utf-8'))}
    source={r['case_id']:r for r in json.loads((OUT/'filtered_hybrid.json').read_text(encoding='utf-8'))}
    previous={r['case_id']:r for r in json.loads((OUT/'filtered_hybrid_review.json').read_text(encoding='utf-8'))}
    results=json.loads((OUT/'combined_hybrid.json').read_text(encoding='utf-8'))
    assert len(results)==60
    overrides={
        'm05':('incorrect','Combined-corpus search returns other triangles, not the requested XYZ YZ=4 cm.'),
        'w01':('incorrect','Now refuses; AB=500 metres is still answerable from the source figure.'),
        'd55':('partial','Square/cube definitions are present, but not 625 or the neither-square-nor-cube conclusion; an unrelated activity is added.'),
        'd56':('incorrect','Answers a missing 50-decimal-pi question with decimal-fraction rules.'),
        'd58':('incorrect','Answers missing conductor thickness in the scoped mathematics mini book with a science description that gives no thickness.')}
    reviews=[]
    for result in results:
        id=result['case_id'];response=result['response']
        same=norm(re.sub(r'\[\d+\]','',response.get('answer','')))==norm(re.sub(r'\[\d+\]','',source[id]['response'].get('answer','')))
        if not same:
            assert id in overrides, f'Unreviewed changed answer: {id}'
        outcome,rationale=overrides[id] if id in overrides else (previous[id]['outcome'],previous[id]['rationale'])
        confidence=response.get('confidence') or {}
        reviews.append({'case_id':id,'scope':'combined','mode':'hybrid','outcome':outcome,'rationale':rationale,
                        'same_answer_body_as_filtered':same,
                        'high_confidence_incorrect':outcome=='incorrect' and response.get('status')=='answered' and
                            (confidence.get('level')=='high' or confidence.get('overall_score',0)>=.75),
                        'response_sha256':hashlib.sha256(json.dumps(response,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
                        'claim_reviews':units(response)})
    (OUT/'combined_hybrid_review.json').write_text(json.dumps(reviews,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Saved source-reviewed combined responses:',len(reviews))


if __name__=='__main__':
    filtered()
    if (OUT/'combined_hybrid.json').exists():
        combined()
