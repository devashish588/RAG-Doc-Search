import copy
import json

import pytest

from backend import local_grounding as ground
from backend import local_inference as local
from backend.schemas import SearchResult


def source(text='Mira is leafless.',page=1,chunk=0):
    return SearchResult(text=text,source='book.pdf',page=page,score=1,metadata=dict(document_id='doc',chunk=chunk,page=page))


def draft(answer='Mira is leafless and lacks chlorophyll.',**info):
    return dict(answer=answer,mode='local_generated',status='answered',inference=dict(provider='ollama_local',model='local',grounding_status='not_semantically_verified',citations=[1],**info))


def proof(text='Mira is leafless.',quote='Mira is leafless.',index=1):
    return dict(text=text,evidence=[dict(context_index=index,quote=quote)])


def selected(text='Mira is leafless.',identifier='1:1'):
    return dict(text=text,evidence_ids=[identifier])


def reply(value):
    return dict(done=True,done_reason='stop',message={'content':json.dumps(value)})


def model(monkeypatch,values):
    sequence=iter(values);calls=[]
    def fake(path,payload,**kwargs):
        calls.append(payload)
        value=next(sequence)
        if isinstance(value,Exception):raise value
        # Model fixtures express their requested excerpt in readable form; the
        # production protocol only accepts IDs from the trusted source list.
        if isinstance(value,dict) and 'claims' in value:
            units=json.loads(payload['messages'][-1]['content']).get('answer_units',[])
            if units:
                value=copy.deepcopy(value)
                for claim in value['claims']:
                    if 'text' in claim:
                        text=claim.pop('text')
                        claim['answer_id']=next((u['answer_id'] for u in units if u['text']==text),'invalid')
                        if claim.get('evidence_ids')==['fabricated']:claim['answer_id']='invalid'
        if isinstance(value,dict) and isinstance(value.get('supported'),list):
            value=copy.deepcopy(value)
            data=json.loads(payload['messages'][-1]['content'])
            value['requested_parts']=[dict(part=p,claim_ids=list(range(1,len(value['supported'])+1)),
                satisfied=bool(value.get('complete'))) for p in data.get('required_parts',[])]
        return reply(value)
    monkeypatch.setattr(local,'rpc',fake)
    return calls


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.setenv('LOCAL_INFERENCE_ENABLED','true')
    monkeypatch.setenv('LOCAL_GROUNDING_ENABLED','true')


def test_exact_quote_is_bound_to_actual_source():
    claims=ground.validate_proofs([proof()], [source()])
    evidence=claims[0]['evidence'][0]
    assert evidence['context_index']==1 and evidence['source']=='book.pdf'
    assert evidence['quote']=='Mira is leafless.'
    assert evidence['normalized_span']==[0,17]


def test_quote_whitespace_normalization_preserves_numbers():
    ground.validate_proofs([proof(quote='A distance is 70 metres.')],[source('A distance is 70\n metres.')])
    with pytest.raises(local.InferenceError):
        ground.validate_proofs([proof(quote='A distance is 700 metres.')],[source('A distance is 70 metres.')])


@pytest.mark.parametrize('claim',[proof(quote='Invented quotation'),proof(quote=''),proof(index=True),proof(index=99),dict(text='',evidence=[dict(context_index=1,quote='Mira')]),dict(text='Claim',evidence=[])])
def test_invalid_proofs_are_rejected(claim):
    with pytest.raises(local.InferenceError):ground.validate_proofs([claim],[source()])


def test_exact_quote_resolves_a_misindexed_reference():
    values=ground.validate_proofs([proof(index=1)],[source('Unrelated fact.'),source(page=2,chunk=1)])
    evidence=values[0]['evidence'][0]
    assert evidence['context_index']==2 and evidence['claimed_context_index']==1


def test_supported_rewrite_removes_unsupported_addition(monkeypatch):
    model(monkeypatch,[dict(claims=[selected()]),dict(supported=[True],complete=True,reason='')])
    original=draft();before=copy.deepcopy(original)
    value=ground.verify('Why does Mira not photosynthesize?',original,[source()])
    assert value['status']=='answered' and 'chlorophyll' not in value['answer']
    assert value['inference']['grounding_status']=='model_checked'
    assert value['inference']['grounding']['claims'][0]['evidence'][0]['quote']=='Mira is leafless.'
    assert original==before


def test_wrong_entity_rejected_even_when_quote_exists(monkeypatch):
    claims=[selected('Mira lacks chlorophyll.')]
    model(monkeypatch,[dict(claims=claims),dict(supported=[False],complete=False,reason='Wrong subject')]*2)
    value=ground.verify('Why does Mira not photosynthesize?',draft(),[source('Mira is leafless. Funga lacks chlorophyll.')])
    assert value['status']=='insufficient_context' and value['inference']['citations']==[]
    assert 'Mira lacks chlorophyll' not in value['answer']


def test_incomplete_multi_subject_answer_is_not_accepted(monkeypatch):
    model(monkeypatch,[dict(claims=[selected()]),dict(supported=[True],complete=False,reason='Second subject missing')]*2)
    value=ground.verify('Compare Mira and Funga.',draft(),[source()])
    assert value['status']=='insufficient_context'


def test_fabricated_quote_gets_only_one_bounded_repair(monkeypatch):
    calls=model(monkeypatch,[dict(claims=[selected(identifier='fabricated')]),dict(claims=[selected()]),dict(supported=[True],complete=True,reason='')])
    value=ground.verify('Describe Mira.',draft(),[source()])
    assert value['status']=='answered' and len(calls)==3
    assert value['inference']['grounding']['attempts']==2


def test_checker_outage_never_returns_unchecked_draft(monkeypatch):
    model(monkeypatch,[TimeoutError('checker offline')])
    value=ground.verify('Describe Mira.',draft(),[source()])
    assert value['status']=='failed' and value['mode']=='grounding_failed'
    assert 'chlorophyll' not in value['answer']


@pytest.mark.parametrize('status',['failed','insufficient_context'])
def test_nonanswered_draft_does_not_call_checker(monkeypatch,status):
    monkeypatch.setattr(local,'rpc',lambda *a,**k:pytest.fail('No unchecked answer to verify'))
    value=draft();value['status']=status
    assert ground.verify('Question',value,[source()])==value


def test_calculation_value_cannot_be_changed_by_checker(monkeypatch):
    model(monkeypatch,[dict(claims=[selected('Calculated result is 82.')])]*2)
    value=ground.verify('Calculate.',draft(calculation={'expression':'9**2','result':'81'}),[source('The result is 81.')])
    assert value['status']=='insufficient_context'


def test_disabled_grounding_is_explicitly_unverified(monkeypatch):
    monkeypatch.setenv('LOCAL_GROUNDING_ENABLED','false')
    monkeypatch.setattr(local,'rpc',lambda *a,**k:pytest.fail('Grounding disabled'))
    assert ground.verify('Question',draft(),[source()])['inference']['grounding_status']=='not_semantically_verified'


def test_retrieval_routes_local_answer_through_grounding(monkeypatch):
    from backend import retrieval,visual_retrieval
    from backend.interfaces import RetrievalResult
    from backend.schemas import SearchRequest
    monkeypatch.setattr(local,'answer',lambda *a:draft())
    monkeypatch.setattr(visual_retrieval,'enrich_results',lambda q,r,s,k:r)
    monkeypatch.setattr(ground,'verify',lambda q,g,r:dict(g,answer='Checked answer [1]'))
    rr=RetrievalResult(chunk_id='doc:0',score=1,rank=1,source='book.pdf',content='Mira is leafless.',metadata=dict(document_id='doc',chunk=0,page=1))
    assert retrieval.run_search(SearchRequest(query='Describe Mira'),[rr]).answer=='Checked answer [1]'


@pytest.mark.parametrize('grounding_status,verdict',[('model_checked','model_supported'),('source_rule_checked','rule_supported')])
def test_api_exposes_claim_specific_quote_without_confidence(monkeypatch,grounding_status,verdict):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from backend import api_v1
    from backend.schemas import SearchResponse
    result=source('Heading. Mira is leafless. Other text.')
    claims=ground.validate_proofs([proof()],[result])
    monkeypatch.setattr(api_v1,'run_search_dense',lambda **kw:[])
    monkeypatch.setattr(api_v1,'run_search',lambda *a,**kw:SearchResponse(query='Describe Mira',answer='Mira is leafless. [1]',results=[result],latency_ms=1,answer_mode='local_generated',inference_status='answered',inference=dict(citations=[1],grounding_status=grounding_status,grounding=dict(claims=claims))))
    app=FastAPI();app.include_router(api_v1.router)
    with TestClient(app) as client:data=client.post('/v1/ask',json=dict(question='Describe Mira')).json()
    assert data['citations'][0]['text_snippet']=='Mira is leafless.'
    assert data['citations'][0]['claim']=='Mira is leafless.'
    assert data['citations'][0]['verdict']==verdict
    assert data['confidence'] is None and data['grounding_metrics'] is None


def test_visual_checker_disagreement_withholds_candidate(monkeypatch):
    ref=dict(context_index=1,source='book.pdf',page=1,sha256='good',bbox=[0,0,10,10],url='/image')
    monkeypatch.setattr(local,'_evidence_images',lambda *a: (['encoded'],[ref]))
    model(monkeypatch,[dict(supported=True,answer='82')])
    value=ground.verify('Read image value',draft(answer='81 [1]',evidence_mode='image_only',visual_evidence=[ref]),[source()])
    assert value['status']=='insufficient_context' and '81' not in value['answer'] and '82' not in value['answer']


def test_changed_visual_asset_fails_before_model_call(monkeypatch):
    ref=dict(context_index=1,sha256='changed')
    monkeypatch.setattr(local,'_evidence_images',lambda *a: (['encoded'],[ref]))
    monkeypatch.setattr(local,'rpc',lambda *a,**k:pytest.fail('Changed image must not be certified'))
    value=ground.verify('Read graph',draft(evidence_mode='image_only',visual_evidence=[dict(context_index=1,sha256='original')]),[source()])
    assert value['status']=='failed'


def test_source_question_alone_is_not_asserted_evidence():
    with pytest.raises(local.InferenceError):
        ground.validate_proofs([proof(text='The surface is blue.',quote='1. Why is the surface blue?')],[source('1. Why is the surface blue?')])


def test_evidence_catalog_ids_resolve_to_verbatim_source():
    catalog=ground.evidence_catalog([source('Mira is leafless. Funga lacks chlorophyll.')])
    assert catalog and catalog[0]['evidence_id']=='1:1'
    claims=ground.resolve_catalog_claims([dict(text='Mira is leafless.',evidence_ids=['1:1'])],catalog)
    checked=ground.validate_proofs(claims,[source('Mira is leafless. Funga lacks chlorophyll.')])
    assert checked[0]['evidence'][0]['quote']=='Mira is leafless. Funga lacks chlorophyll.'
    with pytest.raises(local.InferenceError):ground.resolve_catalog_claims([dict(text='Claim',evidence_ids=['invented'])],catalog)


def test_catalog_handles_long_unbroken_source_without_hanging():
    import subprocess,sys
    code="from backend.local_grounding import evidence_catalog; from backend.schemas import SearchResult; r=SearchResult(text='x'*1200,source='book.pdf',page=1,score=1,metadata={}); c=evidence_catalog([r]); assert 1 <= len(c) <= 5"
    subprocess.run([sys.executable,'-c',code],check=True,timeout=5)


def test_no_source_text_abstains_without_model_call(monkeypatch):
    monkeypatch.setattr(local,'rpc',lambda *a,**k:pytest.fail('No source text to check'))
    assert ground.verify('Question',draft(),[])['status']=='insufficient_context'


def test_calculated_result_before_sentence_period_is_accepted(monkeypatch):
    model(monkeypatch,[dict(claims=[selected('Calculated result: 81.')]),dict(supported=[True],complete=True,reason='')])
    value=ground.verify('Calculate.',draft(calculation={'expression':'9**2','result':'81'}),[source('9 raised to 2 gives 81.')])
    assert value['status']=='answered'


def test_fractional_number_is_not_mistaken_for_integer_result():
    with pytest.raises(local.InferenceError):
        ground._math_check([dict(text='The calculated result is 81.25.',evidence=[dict(quote='9 raised to 2 gives 81.')])],{'expression':'9**2','result':'81'})


def test_genus_species_inference_requires_cited_naming_rule(monkeypatch):
    claim=dict(text='The animal has scientific name Alba viva.',evidence_ids=['1:1'])
    rule=dict(text='The first name is the genus and the second is the species.',evidence_ids=['2:1'])
    model(monkeypatch,[dict(claims=[claim,rule]),dict(supported=[True,True],complete=True,reason='')])
    results=[source('The animal has scientific name Alba viva.'),source('The first name is the genus and the second is the species.',page=2,chunk=1)]
    value=ground.verify('Using the naming rule, identify the genus and species in Alba viva.',draft(),results)
    assert value['status']=='answered' and value['inference']['citations']==[1,2]


def test_power_classification_is_computed_with_explicit_base_scope():
    text=ground._power_claim('Give the value of 7 to power 3 and whether it is a square or cube.',{'expression':'7**3','result':'343'})
    assert '343' in text and 'cube' in text and 'square' in text and 'of 7' in text


def test_classification_cannot_omit_definitions_from_proofs():
    claims=[dict(text='Value 343; third power is a cube rather than square.',evidence=[dict(quote='7 raised to 3 gives 343.')])]
    with pytest.raises(local.InferenceError):ground._required_parts('State value and whether square or cube.',claims,{'expression':'7**3','result':'343'})


@pytest.mark.parametrize('verdict',[dict(supported=[1],complete=True),dict(supported=[],complete=True),dict(supported=[True],complete='yes'),dict(complete=True)])
def test_malformed_checker_verdict_fails_closed(monkeypatch,verdict):
    model(monkeypatch,[dict(claims=[selected()]),verdict])
    assert ground.verify('Describe Mira',draft(),[source()])['status']=='failed'


def test_ambiguous_calculated_unit_is_not_certified(monkeypatch):
    model(monkeypatch,[dict(claims=[selected('Calculated distance is 81 m.')])]*2)
    value=ground.verify('Calculate distance.',draft(calculation={'expression':'9**2','result':'81','unit_status':'ambiguous'}),[source('9 raised to 2. One distance is 81 cm; another is 81 m.')])
    assert value['status']=='insufficient_context'


def test_busy_checker_does_not_release_an_unacquired_lock(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(local,'_LOCK',SimpleNamespace(acquire=lambda **kw:False,release=lambda:pytest.fail('Unacquired lock')))
    assert ground.verify('Describe Mira',draft(),[source()])['status']=='failed'


def test_factual_answer_cannot_transfer_a_neighboring_subject_fact():
    claims=ground.validate_proofs([proof(text='Mira lacks chlorophyll.',quote='Mira is leafless. Funga lacks chlorophyll.')],[source('Mira is leafless. Funga lacks chlorophyll.')])
    with pytest.raises(local.InferenceError,match='verbatim'):
        ground.attest_answer_text('Describe Mira',claims,None)


def test_attested_excerpt_preserves_subject_and_negation():
    claims=ground.validate_proofs([proof(text='Mira does not grow flowers.',quote='Mira does not grow flowers. Funga grows flowers.')],[source('Mira does not grow flowers. Funga grows flowers.')])
    ground.attest_answer_text('Does Mira grow flowers?',claims,None)
    assert claims[0]['attestation']=='source_excerpt'


def test_calculation_does_not_authorize_unrelated_extra_claim():
    claims=[dict(text='Calculated result: 81. Mira is blue.',evidence=[dict(quote='9 raised to 2 gives 81.')])]
    with pytest.raises(local.InferenceError):
        ground.attest_answer_text('Calculate',claims,dict(expression='9**2',result='81'))


def test_answer_id_resolves_only_to_original_source_text():
    units=[dict(answer_id='a1',text='Mira is leafless.')]
    assert ground.resolve_answer_ids([dict(answer_id='a1',evidence_ids=['1:1'])],units)==[dict(text='Mira is leafless.',evidence_ids=['1:1'])]
    with pytest.raises(local.InferenceError):
        ground.resolve_answer_ids([dict(answer_id='a2',evidence_ids=['1:1'])],units)


def test_comparison_cannot_omit_one_requested_subject():
    claims=[dict(text='Maple leaves have a waxy surface.',evidence=[dict(quote='Maple leaves have a waxy surface.')])]
    with pytest.raises(local.InferenceError,match='subject'):
        ground._required_parts('What common protection is described for maple leaves and goose feathers?',claims,None)


def test_taxonomy_answer_must_explain_the_requested_fields():
    claims=[dict(text='The scientific name is Alba viva.',evidence=[dict(quote='The first name is genus and the second is species. The scientific name is Alba viva.')])]
    with pytest.raises(local.InferenceError,match='answer'):
        ground._required_parts('Identify the genus and species in Alba viva.',claims,None)


def test_question_with_numbered_suffix_is_never_an_answer_unit():
    assert not any('Why' in unit for unit in ground.source_answer_units('Why is Mira blue? 2. Mira is leafless.'))


def test_coverage_retrieval_adds_only_existing_literal_subject_unit():
    units=[dict(answer_id='a1',text='Goose feathers have wax.',evidence_ids=['a1']),dict(answer_id='a2',text='Maple leaves have wax.',evidence_ids=['a2'])]
    selected=[dict(answer_id='a1')]
    expanded=ground.add_coverage_units('What common protection is described for maple leaves and goose feathers?',selected,units)
    assert [c['answer_id'] for c in expanded]==['a1','a2']


def test_grounding_prompt_is_bounded_even_for_unicode_math_sources():
    units=[dict(answer_id=f'a{i}',text=('Δ∠αβγ× ' * 30)+str(i),evidence_ids=[f'a{i}']) for i in range(100)]
    content,kept,catalog=ground.bounded_evidence_prompt('Calculate angle',draft(),units,[],None,[])
    assert len((ground.ASSEMBLE+content).encode('utf-8'))<=6500
    assert kept and len(kept)<100
    assert catalog==[] and all(unit in units for unit in kept)


def test_excerpt_keeps_its_actual_sentence_context_when_text_is_duplicated(monkeypatch):
    text='An angle bisector divides an angle into two equal parts.'
    model(monkeypatch,[dict(claims=[selected(text)]),dict(supported=[True],complete=True,reason='')])
    value=ground.verify('Into how many equal parts does an angle bisector divide an angle?',draft(answer=text),[source('Heading: '+text),source(text,page=2,chunk=1)])
    assert value['status']=='answered'
    assert value['inference']['citations']==[2]


def test_line_layout_keeps_formula_with_its_subject_and_units():
    text='Exercise\nArea of rectangle\n= length × breadth (square units)\nDraw the diagram\n' + ('Other instructional text ' * 25)
    units=ground.source_answer_units(text)
    assert any('Area of rectangle = length × breadth (square units)' in unit for unit in units)


def test_native_equation_can_pass_final_attestation(monkeypatch):
    text='Travel time = 4 minutes + 8 minutes = 12 minutes'
    raw='Distance lesson\n'+text+'\nLater explanation '+('words '*80)
    model(monkeypatch,[dict(claims=[selected(text)]),dict(supported=[True],complete=True,reason='')])
    value=ground.verify('What is the travel time in minutes?',draft(answer='12 minutes'),[source(raw)])
    assert value['status']=='answered' and text in value['answer']


def test_visual_agreement_keeps_only_the_agreed_requested_quantity():
    assert ground.visual_agreement('420metres (9 mins)','420 metres')=='420 metres'
    assert ground.visual_agreement('420 metres and 430 metres','420 metres') is None
    assert ground.visual_agreement('420 metres','42 metres') is None
    assert ground.visual_agreement('420 metres','420 minutes') is None


def test_binomial_assignment_is_derived_only_from_positive_rule_and_named_cell():
    results=[source('Living Things: Plant; Scientific Name: Alba viva'),source('The first word is the genus and the second word is the species.',page=2,chunk=1)]
    claims=ground.derive_binomial('Identify the genus and species in Alba viva.',results)
    assert claims[0]['text']=='Genus: Alba. Species: viva.'
    assert claims[0]['attestation']=='deterministic_source_rule'
    assert {e['context_index'] for e in claims[0]['evidence']}=={1,2}
    assert ground.derive_binomial('Identify the genus and species in Alba viva.',results[:1]) is None
    assert ground.derive_binomial('Identify the genus and species in Alba viva.',[results[0],source('The first word is not the genus and the second word is the species.')]) is None


def test_visual_proof_omits_an_unselected_neighboring_picture(monkeypatch):
    refs=[dict(context_index=i,source='book.pdf',page=i,sha256=str(i),bbox=None,url=f'/image{i}') for i in (1,2)]
    monkeypatch.setattr(local,'_evidence_images',lambda *a:(['horse','cow'],refs))
    model(monkeypatch,[dict(supported=True,answer='cow',image_indexes=[2])])
    value=ground.verify('Which animal is grazing?',draft(answer='cow [2]',evidence_mode='image_only',visual_evidence=refs),[source(),source(page=2,chunk=1)])
    assert value['status']=='answered' and value['inference']['citations']==[2]
    assert [e['url'] for e in value['inference']['grounding']['claims'][0]['evidence']]==['/image2']


@pytest.mark.parametrize('indexes',[None,[],[True],[0],[3],['2']])
def test_invalid_selected_image_indexes_fail_closed(monkeypatch,indexes):
    refs=[dict(context_index=i,source='book.pdf',page=i,sha256=str(i),bbox=None,url=f'/image{i}') for i in (1,2)]
    monkeypatch.setattr(local,'_evidence_images',lambda *a:(['horse','cow'],refs))
    model(monkeypatch,[dict(supported=True,answer='cow',image_indexes=indexes)])
    value=ground.verify('Which animal is grazing?',draft(answer='cow',evidence_mode='image_only',visual_evidence=refs),[source(),source(page=2,chunk=1)])
    assert value['status']=='failed' and value['inference']['citations']==[]


def test_numbered_source_items_do_not_inherit_a_previous_subject():
    raw='Observe the perpendicular bisectors.\n\x92 Something more\nI\n(1) Angle bisectors meet at the incentre. Their point lies inside.\nC\n(2) Perpendicular bisectors meet at the circumcentre.'
    units=ground.source_answer_units(raw)
    assert '(1) Angle bisectors meet at the incentre. Their point lies inside.' in units
    assert not any('Observe the perpendicular' in unit and 'incentre' in unit for unit in units)


def test_table_column_lookup_cannot_be_answered_by_its_heading():
    claims=[dict(text='Practice Set 17',evidence=[dict(quote='Practice Set 17')])]
    with pytest.raises(local.InferenceError,match='column'):
        ground._required_parts('In row ii, what is the Score column value?',claims,None)


def test_table_column_lookup_cannot_use_a_different_numbered_row():
    claims=[dict(text='No.: (iii); Score: 8',evidence=[dict(quote='No.: (iii); Score: 8')])]
    with pytest.raises(local.InferenceError,match='row'):
        ground._required_parts('In row ii, what is the Score column value?',claims,None)
