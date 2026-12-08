"""Independent Phase Seven source-role, chart and completeness regressions."""
import json

import pytest

from backend import local_inference as local, local_grounding as ground
from backend.evidence_structure import table_structure, caption_bindings
from backend.schemas import SearchResult


def cell(text='', state='text', owner=None):
    return dict(text=text, state=state, merged_owner=owner, bbox=[0,0,10,10])


def test_merged_headers_and_values_keep_anchor_geometry():
    rows = [[cell('Branch'), cell('Sales'), cell(state='merged', owner=[0,1])],
            [cell(state='merged',owner=[0,0]), cell('Summer'), cell('Winter')],
            [cell('West'), cell('18'), cell('24')],
            [cell(state='merged',owner=[2,0]), cell('21'), cell(state='blank')]]
    value=table_structure(rows)
    assert value['header_rows']==2
    assert value['header_paths'][2]==['Sales','Winter']
    assert value['cells'][1][0]['text']=='West'
    assert value['cells'][1][0]['owner']==[2,0]
    assert value['cells'][1][2]['text']==''
    assert value['cells'][1][2]['state']=='blank'


def test_missing_geometry_and_cyclic_merges_are_not_forward_filled():
    rows=[[cell('Name'),cell('Value')],[cell('West'),cell(state='missing_geometry')],
          [cell(state='merged',owner=[2,0]),cell('6')]]
    value=table_structure(rows)
    assert value['cells'][0][1]['text']==''
    assert value['cells'][1][0]['owner'] is None


def test_external_headers_do_not_consume_first_data_row():
    value=table_structure([[cell('West'),cell('18')]],['Branch','Sales'],external=True)
    assert value['header_rows']==0 and value['cells'][0][0]['text']=='West'


def test_window_retains_complete_reason_and_antecedent_after_preface():
    target='The orlena pouch is a thin membrane joining the limbs. It slows the fall by increasing air resistance.'
    text=('Unrelated preface about the orlena pouch. '*35)+'\n\n'+target+'\n\n'+('Other material. '*50)
    selected=local.source_window('Why does the orlena pouch slow a fall?',text,240)
    assert target in selected
    assert selected in text and len(selected)<=240


def test_evidence_catalog_keeps_whole_source_sentence():
    sentence='The copper valve closes because '+('the pressure rises and '*12)+'the chamber becomes full.'
    row=SearchResult(text=sentence,source='fixture.pdf',page=4,score=1)
    catalog=ground.evidence_catalog([row],'Why does the copper valve close?')
    assert any(ground.normalize(sentence) in c['quote'] for c in catalog)


def test_caption_binding_does_not_collect_neighbor_caption():
    regions=[dict(kind='image',bbox=[10,50,150,150]),dict(kind='image',bbox=[180,50,320,150])]
    blocks=[(20,155,145,170,'Fig. 2.1 A bird'),(185,155,315,170,'Fig. 2.2 A fish')]
    caption_bindings(blocks,regions,400,300)
    assert regions[0]['captions'][0]['text']=='Fig. 2.1 A bird'
    assert regions[0]['context_bbox'][2]<180
    assert regions[1]['captions'][0]['text']=='Fig. 2.2 A fish'


def test_ambiguous_caption_remains_unbound():
    regions=[dict(kind='image',bbox=[10,50,150,150]),dict(kind='image',bbox=[160,50,300,150])]
    caption_bindings([(10,155,300,170,'Fig. 2.1 Two objects')],regions,400,300)
    assert all('captions' not in r for r in regions)


def test_typed_percent_uses_definitional_scale_with_printed_rate():
    assert local.calculate('12000+12000*percent(7.5)*2')=='13800'
    assert local.operands_supported('12000+12000*percent(7.5)*2',
        'The principal is 12,000 credits for 2 years at 7.5 percent annually.')
    assert not local.operands_supported('12000+12000*percent(7.5)*2',
        'The principal is 12,000 credits for 2 years. The other measurement is 7.5 metres.')


@pytest.mark.parametrize('expression',['percent(3,4)','percent(x)','percent(percent(5))','percent(5)+1'])
def test_percent_does_not_authorize_unprinted_literals(expression):
    try:
        assert not local.operands_supported(expression,'The rate is 5 percent.')
    except (ValueError,SyntaxError):
        pass


def test_quantity_bindings_preserve_context_and_operand_span():
    rows=[SearchResult(text='A force of 135N acts on the object.',source='fixture',page=2,score=1),
          SearchResult(text='Its displacement is 8m.',source='fixture',page=3,score=1)]
    bindings=local.bind_operands('135*8',rows,[1,2])
    assert {b['context_index']for b in bindings}=={1,2}
    for binding in bindings:
        row=rows[binding['context_index']-1]
        a,b=binding['span']
        assert row.text[a:b]==binding['literal']


def test_quantity_bindings_do_not_use_an_uncited_context():
    rows=[SearchResult(text='There are 9 packs.',source='fixture',score=1),
          SearchResult(text='Each holds 4 items.',source='fixture',score=1)]
    with pytest.raises(local.CalculationError):
        local.bind_operands('9*4',rows,[1])


def test_generated_row_numbers_do_not_authorize_arithmetic_inputs():
    assert local.source_numbers('Table 1, row 2. Branch: West; Sales: 18.')=={18}


def test_work_unit_is_derived_from_original_operand_units_only():
    rows=[SearchResult(text='The force is 135 N.',source='fixture',score=1),
          SearchResult(text='The displacement is 8 m.',source='fixture',score=1)]
    assert local._derived_product_unit('135*8',rows,[1,2])=='J'
    assert local._derived_product_unit('135*8',rows,[1]) is None
    rows[1].text='The displacement is 8 cm.'
    assert local._derived_product_unit('135*8',rows,[1,2]) is None


def test_work_unit_does_not_choose_between_competing_quantities():
    row=SearchResult(text='Force 135 N. Displacement 8 m. Another length is 8 cm.',source='fixture',score=1)
    assert local._derived_product_unit('135*8',[row],[1]) is None


def test_structured_chart_rejects_extra_answer_categories(monkeypatch):
    from backend import chart_evidence as charts
    ref=dict(context_index=1,source='fixture',page=1,sha256='pixels',bbox=[0,0,100,100],url='/source')
    monkeypatch.setattr(local,'_evidence_images',lambda *a:(['pixels'],[ref]))
    plan=dict(operation='greater',left_series='Morning',right_series='Evening',category='')
    monkeypatch.setattr(ground,'_chat',lambda system,*a,**k:chart() if system==charts.READ_SYSTEM else plan)
    draft=dict(answer='A, B (Morning > Evening). [1]',inference=dict(evidence_mode='structured_chart',
        chart_observation=chart(),chart_plan=plan,visual_evidence=[ref]))
    assert ground._visual_check('Which groups have more Morning pupils in the chart?',draft,[])==[]


def test_chart_word_alone_routes_comparison_to_structured_draft(monkeypatch):
    from backend import chart_evidence as charts
    ref=dict(context_index=1,source='fixture',page=1,sha256='pixels',bbox=[0,0,100,100],url='/source')
    monkeypatch.setattr(local,'_evidence_images',lambda *a:(['pixels'],[ref]))
    plan=dict(operation='greater',left_series='Morning',right_series='Evening',category='')
    def rpc(path,payload,**kwargs):
        data=chart() if payload['messages'][0]['content']==charts.READ_SYSTEM else plan
        return dict(done=True,message=dict(content=json.dumps(data)))
    monkeypatch.setattr(local,'rpc',rpc)
    row=SearchResult(text='Read the chart.',source='fixture',score=1)
    draft=local.answer('Which groups have more Morning pupils in the chart?',[row])
    assert draft['status']=='answered' and draft['inference']['evidence_mode']=='structured_chart'
    assert [r['category']for r in draft['inference']['chart_selected_rows']]==['A']


def test_requested_parts_require_separate_judgements_even_if_complete_is_true(monkeypatch):
    rows=[SearchResult(text='North has a literacy rate of 78 percent. South has a literacy rate of 83 percent.',
                       source='fixture',page=1,score=1)]
    def chat(system,content,schema,**kwargs):
        if system==ground.JUDGE:
            parts=ground.requested_parts('Give the literacy rates for North and South.')
            return dict(supported=[True],complete=True,reason='looks relevant',
                        requested_parts=[dict(part=p,claim_ids=[] if 'South' in p else [1],
                            satisfied='South' not in p) for p in parts])
        data=json.loads(content)
        unit=next(u for u in data['answer_units']if u['text']=='North has a literacy rate of 78 percent.')
        return dict(claims=[dict(answer_id=unit['answer_id'])])
    monkeypatch.setattr(ground,'_chat',chat)
    claims,_,_=ground._text_check('Give the literacy rates for North and South.',dict(answer='North 78%',inference={}),rows)
    assert not claims


def chart():
    return dict(categories=['A','B','C'],series=['Morning','Evening'],unit='pupils',
                values=[['14','12'],['11','11'],['8','13']],readable=True)


def test_chart_comparison_uses_all_categories_and_exact_series_roles():
    from backend.chart_evidence import compare
    answer,rows=compare(chart(),dict(operation='greater',left_series='Morning',right_series='Evening',category=''))
    assert [r['category'] for r in rows]==['A']
    assert 'B' not in answer and 'C' not in answer


@pytest.mark.parametrize('mutation',['missing','duplicate','unreadable','wrong_width','injection'])
def test_chart_observations_fail_closed(mutation):
    from backend.chart_evidence import compare
    observation=chart()
    if mutation=='missing':observation['values'][0][0]=None
    if mutation=='duplicate':observation['series']=['Morning','morning']
    if mutation=='unreadable':observation['readable']=False
    if mutation=='wrong_width':observation['values'][1]=['12']
    if mutation=='injection':observation['values'][0][0]='__import__("os")'
    with pytest.raises(ValueError):
        compare(observation,dict(operation='greater',left_series='Morning',right_series='Evening',category=''))


def test_chart_reread_agreement_does_not_accept_different_cell_values():
    from backend.chart_evidence import agreement
    a,b=chart(),chart()
    b['values'][1][0]='12'
    assert not agreement(a,b)
    assert agreement(a,chart())


def test_chart_extrema_keep_ties_and_reject_unknown_labels():
    from backend.chart_evidence import compare
    a=chart();a['values'][1][0]='14'
    _,rows=compare(a,dict(operation='maximum',left_series='Morning',right_series='',category=''))
    assert [r['category']for r in rows]==['A','B']
    with pytest.raises(ValueError):compare(a,dict(operation='value',left_series='Morning',right_series='',category='D'))


def test_caption_context_asset_is_served_only_when_registered(tmp_path,monkeypatch):
    from backend import api_v1
    folder=tmp_path/'registered';folder.mkdir()
    page=folder/'page-1.png';context=folder/'page-1-region-1-context.png'
    for path in (page,context):path.write_bytes(b'fixture')
    evidence=dict(page_asset=str(page),regions=[dict(asset=str(page),context_asset=str(context))],tables=[])
    monkeypatch.setattr(api_v1,'_pdf_evidence',lambda *a:(evidence,folder))
    assert api_v1.get_pdf_evidence_asset('doc',1,context.name).path==folder/context.name
    with pytest.raises(api_v1.APIError):api_v1.get_pdf_evidence_asset('doc',1,'unregistered.png')


def test_real_pdf_extraction_indexes_resolved_merged_row_owner(tmp_path,monkeypatch):
    import pymupdf
    from backend import pdf_extraction as extraction
    monkeypatch.setattr(extraction,'DATA_DIR',tmp_path/'runtime')
    path=tmp_path/'table.pdf'
    with pymupdf.open() as pdf:
        p=pdf.new_page(width=400,height=250)
        for x in (40,180,320):p.draw_line((x,50),(x,170))
        for y in (50,90,170):p.draw_line((40,y),(320,y))
        p.draw_line((180,130),(320,130))
        for x,y,text in [(50,75,'Branch'),(190,75,'Sales'),(50,115,'West'),(190,115,'18'),(190,155,'24')]:
            p.insert_text((x,y),text)
        pdf.save(path)
    documents=extraction.extract_pdf(path)
    rows=[d for d in documents if d.metadata.get('content_type')=='table']
    assert len(rows)==2 and all('Branch: West' in d.page_content for d in rows)
    cells=json.loads(rows[1].metadata['table_cells'])
    assert cells[0]['owner']==[1,0] and cells[0]['text']=='West'
    assert cells[1]['header_path']==['Sales']


def test_chart_verifier_accepts_only_same_structured_reading_and_plan(monkeypatch):
    from backend import chart_evidence as charts
    ref=dict(context_index=1,source='fixture',page=1,sha256='pixels',bbox=[0,0,100,100],url='/source')
    monkeypatch.setattr(local,'_evidence_images',lambda *a:(['pixels'],[ref]))
    plan=dict(operation='greater',left_series='Morning',right_series='Evening',category='')
    monkeypatch.setattr(ground,'_chat',lambda system,*a,**k:chart() if system==charts.READ_SYSTEM else plan)
    draft=dict(answer='A (Morning > Evening). [1]',inference=dict(evidence_mode='structured_chart',
        chart_observation=chart(),chart_plan=plan,visual_evidence=[ref]))
    claims=ground._visual_check('Which groups have more Morning pupils in the chart?',draft,[])
    assert claims[0]['attestation']=='deterministic_chart_comparison'
    assert claims[0]['evidence'][0]['image_sha256']=='pixels'


def test_missing_requested_part_protocol_fails_closed(monkeypatch):
    rows=[SearchResult(text='North is green.',source='fixture',score=1)]
    def chat(system,content,schema,**kwargs):
        if system==ground.JUDGE:return dict(supported=[True],complete=True,reason='')
        return dict(claims=[dict(answer_id=json.loads(content)['answer_units'][0]['answer_id'])])
    monkeypatch.setattr(ground,'_chat',chat)
    with pytest.raises(local.InferenceError,match='requested-part'):
        ground._text_check('What color is North?',dict(answer='green',inference={}),rows)


def test_calculation_provenance_is_retained_without_duplicating_source_quotes_in_prompt():
    calculation=dict(expression='9*4',result='36',operand_bindings=[dict(value=str(i),context_index=1,
        span=[0,1],literal=str(i),quote='Repeated source provenance. '*30,source='fixture.pdf',page=1,
        cell_candidates=[]) for i in range(12)])
    draft=dict(answer='36',inference=dict(calculation=calculation))
    units=[dict(answer_id='computed',text='Calculated result: 36.')]
    catalog=[dict(evidence_id='p',context_index=1,quote='There are 9 packs of 4 items.')]
    content,_,_=ground.bounded_evidence_prompt('Calculate the total.',draft,units,catalog,calculation,[])
    assert len((ground.ASSEMBLE+content).encode())<=6500
    assert 'Repeated source provenance' not in content
    assert len(calculation['operand_bindings'])==12


def test_semantic_payload_preserves_proof_text_without_audit_metadata_duplication():
    claims=[dict(claim_id=1,text='West sales are 18.',attestation='source_excerpt',evidence=[dict(
        context_index=2,quote='West sales are 18.',source='long-path/'*1000,normalized_span=[0,18])]),
        dict(claim_id=2,text='Calculated result: 7.',evidence=[dict(context_index=2,
            quote='West sales are 18. East sales are 11.',chunk_id='long-id/'*1000)])]
    payload=ground.semantic_prompt('Calculate the difference.',claims,dict(expression='18-11',result='7'),['difference'])
    assert len((ground.JUDGE+payload).encode())<=6500
    value=json.loads(payload)
    assert value['claims'][0]['evidence']==[dict(context_index=2,quote='West sales are 18.')]
    assert value['claims'][1]['evidence'][0]['quote']=='West sales are 18. East sales are 11.'
    assert claims[0]['evidence'][0]['source'].startswith('long-path/')


def test_chart_series_comparison_at_one_category_preserves_ties():
    from backend.chart_evidence import compare
    plan=dict(operation='series_maximum',left_series='',right_series='',category='A')
    answer,rows=compare(chart(),plan)
    assert answer=='A: Morning = 14 pupils.' and rows[0]['selected_series']==['Morning']
    plan['category']='B'
    answer,rows=compare(chart(),plan)
    assert rows[0]['selected_series']==['Morning','Evening']
    plan['category']='unknown'
    with pytest.raises(ValueError):compare(chart(),plan)


def test_repeated_same_value_keeps_occurrences_without_spurious_ambiguity_error():
    row=SearchResult(text=('There are 2 units. '*30)+'The multiplier is 13.',source='fixture',score=1)
    bindings=local.bind_operands('2*13',[row],[1])
    assert len(bindings)==2
    repeated=next(b for b in bindings if b['value']=='2')
    assert len(repeated['occurrences'])==30
    assert all(row.text[a:b]=='2' for a,b in repeated['occurrences'])


def test_chart_parameter_schema_enforces_operation_specific_axes():
    from backend.chart_evidence import plan_schema
    schema=plan_schema('series_maximum',chart())['properties']
    assert schema['left_series']['enum']==[''] and schema['right_series']['enum']==['']
    assert schema['category']['enum']==['A','B','C']
    schema=plan_schema('greater',chart())['properties']
    assert schema['category']['enum']==['']
    assert schema['left_series']['enum']==['Morning','Evening']


def test_chart_category_enum_cannot_substitute_a_missing_requested_category():
    from backend.chart_evidence import validate_question_plan
    with pytest.raises(ValueError):
        validate_question_plan('Who produced more in 2025?',dict(category='2014'))
    validate_question_plan('Who produced more in 2014?',dict(category='2014'))
    with pytest.raises(ValueError):validate_question_plan('What is a chart?',dict(category='A'))
