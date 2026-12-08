"""Independent arithmetic and proof-budget regressions; no corpus answers."""
import json
import pytest
from backend import local_inference as local, local_grounding as ground
from backend.schemas import SearchResult


def verdict(content, supported, complete, reason):
    parts=json.loads(content)['required_parts']
    return dict(supported=supported,complete=complete,reason=reason,requested_parts=[
        dict(part=p,claim_ids=[i+1 for i,flag in enumerate(supported) if flag],satisfied=complete) for p in parts])


@pytest.mark.parametrize('expression,expected',[
    ('0.1+0.2','3/10'), ('16000+16000*6.25*3/100','19000'),
    ('1.50/0.25','6'), ('-.5+2.75','9/4')])
def test_decimal_arithmetic_is_exact(expression,expected):
    assert local.calculate(expression)==expected


def test_decimal_operands_cannot_be_authorized_by_separate_digits():
    assert not local.operands_supported('6.25*4','There are 6 red markers, 25 blue markers and 4 boxes.')
    assert local.operands_supported('6.25*4','The rate is 6.25 and the period is 4.')
    assert local.operands_supported('16000+3','The principal is 16,000 with 3 extra units.')


def test_result_matching_does_not_confuse_a_fraction_with_its_numerator():
    assert not local.result_supported('81','The printed value is 81/2.')
    assert local.result_supported('81/2','The printed value is 81/2.')
    assert local.result_supported('3/10','The printed value is 0.3.')
    assert local.result_supported('-7/3','The printed value is \u2212 7/3.')
    assert not local.result_supported('7/3','The printed value is \u2212 7/3.')


def test_grouped_source_values_are_not_split_into_smaller_operands():
    assert local.source_numbers('The amount is 1,60,000.')=={160000}
    assert not local.operands_supported('60000+1','The amount is 1,60,000.')
    assert local.source_numbers('Code: '+('9'*5000))==set()


def test_calculation_budget_preserves_distributed_premises():
    calculation=dict(expression='16000+16000*6.25*3/100',result='19000',unit_status='not_applicable')
    original=dict(answer='19000',inference=dict(calculation=calculation))
    units=[dict(answer_id='computed',text='Calculated result: 19000.')]
    units += [dict(answer_id=f'a{i}',text=f'Unrelated archive account {i}. '+('context '*20)) for i in range(40)]
    catalog=[dict(evidence_id='p',quote='The principal is 16,000.',context_index=1),
        dict(evidence_id='r',quote='The annual rate is 6.25 percent for 3 years.',context_index=2),
        dict(evidence_id='scale',quote='A percent is measured per 100.',context_index=3)]
    catalog += [dict(evidence_id=f'e{i}',quote='Archive records contain unrelated descriptions. '*5,context_index=4) for i in range(20)]
    content,kept,passages=ground.bounded_evidence_prompt('Calculate the final amount.',original,units,catalog,calculation,[])
    assert len((ground.ASSEMBLE+content).encode('utf8'))<=6500
    assert {'p','r','scale'}<={p['evidence_id']for p in passages}
    assert any(u['answer_id']=='computed'for u in kept)


def test_comma_grouped_result_is_valid_calculation_source_proof():
    ground._math_check([dict(text='Calculated result: 19000.',evidence=[dict(quote='The amount returned is 19,000.')])],
        dict(expression='16000+3000',result='19000',unit_status='not_applicable'))


def model_response(expression):
    return dict(done=True,message=dict(content=json.dumps(dict(answer='computed value',sufficient=True,
        citations=[1],basis='calculation',calculation=expression,explanation=''))))


@pytest.mark.parametrize('initial',['x*4','1/0'])
def test_invalid_arithmetic_gets_one_source_bound_repair(monkeypatch,initial):
    calls=[]
    def rpc(path,payload,**kwargs):
        calls.append(payload)
        return model_response(initial if len(calls)==1 else '6.25*4')
    monkeypatch.setattr(local,'rpc',rpc)
    rows=[SearchResult(text='The rate is 6.25 and the period is 4.',source='independent guide',page=1,score=1,metadata={})]
    value=local.answer('Calculate the product.',rows)
    assert value['status']=='answered'
    assert value['inference']['calculation']['result']=='25'
    assert value['inference']['generation_attempts']==2
    assert len(calls)==2
    assert 'repair' in calls[1]['messages'][1]['content'].lower()
    assert rows[0].text in calls[1]['messages'][1]['content']


def test_repair_attempt_count_is_bounded_and_never_executes_model_code(monkeypatch,tmp_path):
    marker=tmp_path/'must-not-exist'
    expression=f'open({str(marker)!r}, "w")'
    calls=[]
    monkeypatch.setattr(local,'rpc',lambda *a,**k:(calls.append(1) or model_response(expression)))
    row=SearchResult(text='Source value is 4.',source='guide',page=1,score=1,metadata={})
    value=local.answer('Calculate the total.',[row])
    assert value['status']=='failed' and len(calls)==2
    assert not marker.exists()
    assert value['inference']['generation_attempts']==2


def test_unrelated_transport_errors_are_not_calculation_retried(monkeypatch):
    calls=[]
    def rpc(*a,**k):
        calls.append(1);raise OSError('offline')
    monkeypatch.setattr(local,'rpc',rpc)
    row=SearchResult(text='Source value is 4.',source='guide',page=1,score=1,metadata={})
    assert local.answer('Calculate the total.',[row])['status']=='failed'
    assert len(calls)==1


def test_native_fact_alongside_calculation_uses_its_own_source_binding(monkeypatch):
    rows=[SearchResult(text='There are 9 packs with 4 items in each pack.',source='guide',page=1,score=1,metadata={}),
        SearchResult(text='Remaining capacity is 12 slots.',source='guide',page=2,score=1,metadata={})]
    def chat(system,content,schema,**kwargs):
        if system==ground.JUDGE:return verdict(content,supported=[True,True],complete=True,reason='Both requested outputs are present.')
        data=json.loads(content)
        return dict(claims=[dict(answer_id=next(u['answer_id']for u in data['answer_units'] if u['text']==text),
            evidence_ids=[next(c['evidence_id']for c in data['source_catalog'] if '9 packs' in c['quote'])])
            for text in ['Calculated result: 36.','Remaining capacity is 12 slots.']])
    monkeypatch.setattr(ground,'_chat',chat)
    draft=dict(answer='36 and 12 slots',inference=dict(calculation=dict(expression='9*4',result='36',unit_status='not_applicable')))
    claims,_,_=ground._text_check('Give total items and remaining capacity.',draft,rows)
    assert len(claims)==2
    assert claims[1]['evidence'][0]['context_index']==2


def test_calculated_claim_cannot_borrow_another_claims_premises():
    claims=[dict(text='Calculated result: 36.',evidence=[dict(quote='There are 9 packs.')]),
        dict(text='Each pack contains 4 items.',evidence=[dict(quote='Each pack contains 4 items.')])]
    with pytest.raises(local.InferenceError,match='Calculation'):
        ground._math_check(claims,dict(expression='9*4',result='36'))


def test_pdf_spacing_and_unicode_minus_keep_the_operand_sign():
    assert local.operands_supported('-84/12','Compute (- 84) divided by 12.')
    assert local.operands_supported('-84/12','Compute (\u221284) divided by 12.')
    assert not local.operands_supported('84/12','Compute (\u221284) divided by 12.')


def test_numeric_inputs_can_touch_quantity_units_or_coefficients():
    assert local.operands_supported('120*7','A force of 120N acts over 7m.')
    assert local.source_numbers('Mass 3.5kg; speed 12cm/s.')=={local.Fraction('3.5'),12}


def test_quantity_matching_does_not_split_scientific_notation_or_identifiers():
    assert local.source_numbers('Code A120 and 1e3 and 12_34.')==set()


@pytest.mark.parametrize('complete',[True,False])
def test_pruned_claims_must_pass_a_new_completeness_check(monkeypatch,complete):
    rows=[SearchResult(text='There are 9 packs with 4 items in each pack.',source='guide',page=1,score=1,metadata={}),
        SearchResult(text='South station has blue walls.',source='guide',page=2,score=1,metadata={})]
    calls=[]
    def chat(system,content,schema,**kwargs):
        calls.append(system);data=json.loads(content)
        if system==ground.ASSEMBLE:
            return dict(claims=[dict(answer_id=next(u['answer_id']for u in data['answer_units']if u['text']==text),
                evidence_ids=[next(c['evidence_id']for c in data['source_catalog']if '9 packs' in c['quote'])])
                for text in ['Calculated result: 36.','South station has blue walls.']])
        if calls.count(ground.JUDGE)==1:return verdict(content,supported=[True,False],complete=False,reason='The wall color is irrelevant to the requested output.')
        assert len(data['claims'])==1
        return verdict(content,supported=[True],complete=complete,reason='Complete.' if complete else 'The remaining requested capacity is still missing.')
    monkeypatch.setattr(ground,'_chat',chat)
    draft=dict(answer='36 and blue',inference=dict(calculation=dict(expression='9*4',result='36',unit_status='not_applicable')))
    query='Calculate total items.' if complete else 'Calculate total items and give North station remaining capacity.'
    claims,_,_=ground._text_check(query,draft,rows)
    assert bool(claims)==complete
    assert calls.count(ground.ASSEMBLE)==1
    assert calls.count(ground.JUDGE)==2


def test_calculation_budget_keeps_required_classification_rules():
    calculation=dict(expression='4**5',result='1024',unit_status='not_applicable')
    query='Compute 4 to power 5 and classify whether it is a square or cube.'
    query+=' Give the source-supported interpretation and the original definitions.'*8
    trusted=ground._calculated_text(query,calculation)
    units=[dict(answer_id='value',text=trusted)]+[dict(answer_id=f'a{i}',text=('Compute archive square cube context '*9)[:320])for i in range(30)]
    catalog=[dict(evidence_id='p',quote='Original example: 4 to power 5.',context_index=1),
        dict(evidence_id='square',quote='The second power of a number is called its square. '+('Source details. '*20),context_index=2),
        dict(evidence_id='cube',quote='The third power of a number is called its cube. '+('Source details. '*20),context_index=3)]
    content,_,passages=ground.bounded_evidence_prompt(query,dict(answer='1024'),units,catalog,calculation,[])
    assert {'square','cube'}<={p['evidence_id']for p in passages}
    assert len((ground.ASSEMBLE+content).encode('utf8'))<=6500


def test_arithmetic_only_rules_do_not_change_non_math_system_prompt(monkeypatch):
    calls=[]
    def rpc(path,payload,**kwargs):
        calls.append(payload)
        return dict(done=True,message=dict(content=json.dumps(dict(answer='Green.',sufficient=True,citations=[1],basis='text',calculation='',explanation=''))))
    monkeypatch.setattr(local,'rpc',rpc)
    row=SearchResult(text='The station is green.',source='guide',page=1,score=1,metadata={})
    local.answer('What color is the station?',[row])
    assert 'never substitute a precomputed' not in calls[0]['messages'][0]['content']
    local.answer('Calculate total items.',[row])
    assert 'never substitute a precomputed' in calls[1]['messages'][0]['content']


def test_source_rule_classification_selects_its_complete_trusted_answer(monkeypatch):
    rows=[SearchResult(text='Original example: 4 raised to power 5 gives 1024.',source='guide',page=1,score=1,metadata={}),
        SearchResult(text='The second power of a number is called its square.',source='guide',page=2,score=1,metadata={}),
        SearchResult(text='The third power of a number is called its cube.',source='guide',page=3,score=1,metadata={})]
    def chat(system,content,schema,**kwargs):
        assert len((system+content).encode('utf8'))<=6500
        if system==ground.JUDGE:return verdict(content,supported=[True],complete=True,reason='Value and source-defined classification present.')
        data=json.loads(content)
        assert schema['properties']['claims']['maxItems']==1
        assert len(data['answer_units'])==1
        return dict(claims=[dict(answer_id=data['answer_units'][0]['answer_id'],evidence_ids=[next(p['evidence_id']for p in data['source_catalog']if 'Original example' in p['quote'])])])
    monkeypatch.setattr(ground,'_chat',chat)
    claims,_,_=ground._text_check('Compute 4 to power 5 and explain whether it is a square or cube.',
        dict(answer='1024',inference=dict(calculation=dict(expression='4**5',result='1024',unit_status='not_applicable'))),rows)
    assert len(claims)==1 and len(claims[0]['evidence'])==3


def test_missing_proper_name_is_not_replaced_by_a_generic_category(monkeypatch):
    rows=[SearchResult(text='The metal parts are made by a local factory.',source='guide',page=1,score=1,metadata={})]
    calls=[]
    def chat(system,content,schema,**kwargs):
        calls.append(system)
        if system==ground.JUDGE:return dict(supported=[True],complete=True,reason='Exact requested source fact.')
        unit=json.loads(content)['answer_units'][0]
        return dict(claims=[dict(answer_id=unit['answer_id'])])
    monkeypatch.setattr(ground,'_chat',chat)
    monkeypatch.setenv('LOCAL_INFERENCE_ENABLED','true');monkeypatch.setenv('LOCAL_GROUNDING_ENABLED','true')
    draft=dict(status='insufficient_context',mode='local_abstained',answer='Not enough evidence.',inference=dict(basis='text',evidence_mode='text'))
    value=ground.verify('What is the proper name of the factory?',draft,rows)
    assert value['status']=='insufficient_context'
    assert not calls


def test_text_abstention_does_not_create_a_missing_fact(monkeypatch):
    monkeypatch.setenv('LOCAL_INFERENCE_ENABLED','true');monkeypatch.setenv('LOCAL_GROUNDING_ENABLED','true')
    calls=[]
    monkeypatch.setattr(ground,'_chat',lambda *a,**k:(calls.append(1) or dict(claims=[])))
    rows=[SearchResult(text='The archive is open on Tuesday.',source='guide',page=1,score=1,metadata={})]
    draft=dict(status='insufficient_context',mode='local_abstained',answer='Not enough evidence.',inference=dict(basis='text',evidence_mode='text'))
    value=ground.verify('What is the archive telephone number?',draft,rows)
    assert value['status']=='insufficient_context' and not calls


def test_failed_generation_is_not_reclassified_as_text_abstention(monkeypatch):
    monkeypatch.setattr(ground,'_chat',lambda *a,**k:pytest.fail('Operational generation failures must remain explicit'))
    draft=dict(status='failed',mode='inference_failed',answer='offline',inference={})
    assert ground.verify('Question',draft,[])==draft


def test_contrast_with_extracts_both_requested_subjects():
    assert ground.comparison_subjects('Contrast how Alder obtains food with how Beech moves and breathes.')==['Alder','Beech']


def test_coverage_replaces_redundant_subject_units_inside_the_claim_limit():
    units=[dict(answer_id=f'n{i}',text=f'North station has feature {i}.')for i in range(4)]
    units.append(dict(answer_id='south',text='South station has copper tokens.'))
    selected=[dict(answer_id=f'n{i}')for i in range(4)]
    repaired=ground.add_coverage_units('Compare North station and South station.',selected,units)
    assert len(repaired)==4
    assert any(c['answer_id']=='south'for c in repaired)
    assert any(c['answer_id'].startswith('n')for c in repaired)
