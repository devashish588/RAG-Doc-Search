"""Independent fixtures for failure classes; no held-out questions or values."""
import json
from pathlib import Path
import pytest
from PIL import Image
from backend import local_inference as local
from backend.schemas import SearchResult

def result(text,**metadata):
    return SearchResult(text=text,source='field-guide.pdf',page=1,score=1,
        metadata=dict(document_id='a'*32,**metadata))

def reply(**changes):
    value=dict(answer='Nine.',sufficient=True,citations=[1],basis='text',calculation='',explanation='')
    value.update(changes)
    return dict(done=True,message={'content':json.dumps(value)})

def test_relevant_tail_is_not_lost_to_a_prefix_only_window():
    text=('Unrelated introductory material. '*60)+'\nThe orlena pouch is a flexible membrane connecting two limbs.'
    context,included,truncated=local._generation_context('What is the orlena pouch?', [result(text)], '')
    assert 'flexible membrane connecting two limbs' in context
    assert included==[1] and truncated==[1]
    assert len(context.encode())<7500


def test_proof_catalog_preserves_the_relevant_tail_too():
    from backend import local_grounding as ground
    text=('Unrelated introductory material. '*60)+'\nThe orlena pouch is a flexible membrane connecting two limbs.'
    catalog=ground.evidence_catalog([result(text)], 'What is the orlena pouch?')
    assert any('flexible membrane connecting two limbs' in item['quote'] for item in catalog)

def test_native_table_lookup_cannot_select_a_visual_only_basis(monkeypatch,tmp_path):
    monkeypatch.setenv('LOCAL_INFERENCE_ENABLED','true')
    monkeypatch.setattr(local,'DATA_DIR',tmp_path)
    asset=tmp_path/'pdf_assets/v2/control/page-1.png';asset.parent.mkdir(parents=True)
    Image.new('RGB',(100,100),'white').save(asset)
    calls=[]
    def rpc(path,payload,**kwargs):
        calls.append(payload);return reply()
    monkeypatch.setattr(local,'rpc',rpc)
    local.answer('What is the frequency in this table?', [result('Score: 2; Frequency: 9',page_asset=str(asset),content_type='table')])
    assert 'visual' not in calls[0]['format']['properties']['basis']['enum']

def test_cover_request_is_visual_but_ordinary_cover_verb_is_not():
    assert local.visual_question('What appears on the front cover of the field guide?')
    assert local.visual_question('Describe the back-cover illustration.')
    assert not local.visual_question('What topics does this chapter cover?')

@pytest.mark.parametrize('side,page',[('front',1),('back',3)])
def test_cover_lookup_uses_registered_page_boundaries_even_without_hints(tmp_path,monkeypatch,side,page):
    from backend import visual_retrieval,ingestion
    monkeypatch.setattr(visual_retrieval,'DATA_DIR',tmp_path)
    directory=tmp_path/'pdf_assets/v2/guide';directory.mkdir(parents=True)
    summary=dict(page_count=3,manifest_path=str(directory/'manifest.json'))
    (directory/'manifest.json').write_text(json.dumps(dict(document_sha256='source-sha')))
    for number in [1,3]:
        asset=directory/f'page-{number}.png';Image.new('RGB',(100,100),'white').save(asset)
        (directory/f'page-{number}.json').write_text(json.dumps(dict(page=number,width=100,height=100,
            page_asset=str(asset),evidence_path=str(directory/f'page-{number}.json'),normalized_native_text='Source cover text',
            potential_math_layout=False,regions=[],tables=[])))
    monkeypatch.setattr(ingestion,'list_document_statuses',lambda:[dict(document_id='a'*32,
        filename='field-guide.pdf',status='complete',extraction_summary=summary)])
    found=visual_retrieval.enrich_results(f'What appears on the {side} cover of the field guide?',
        [result('A different inside page.').model_copy(update={'page':2})],None,5)
    assert len(found)==1 and found[0].page==page
    assert found[0].source=='field-guide.pdf'
    assert found[0].text=='Source cover text'

def test_cover_proof_cannot_point_to_an_inside_illustration():
    from backend import local_grounding as ground
    rows=[result('Inside illustration',pdf_summary=json.dumps(dict(page_count=8)))]
    claims=[dict(evidence=[dict(context_index=1,page=3)])]
    assert ground.visual_scope_error('Describe the front cover.',claims,rows)
    claims[0]['evidence'][0]['page']=1
    assert ground.visual_scope_error('Describe the front cover.',claims,rows) is None

def test_compound_question_can_select_separate_source_claims(monkeypatch):
    from backend import local_grounding as ground
    rows=[result('North station uses silver tokens.'),result('South station uses copper tokens.')]
    seen=[]
    def chat(system,content,schema,**kwargs):
        seen.append(schema)
        if system==ground.JUDGE:
            return dict(supported=[True,True],complete=True,reason='Both requested values are present.',
                requested_parts=[dict(part=p,claim_ids=[1,2],satisfied=True) for p in json.loads(content)['required_parts']])
        units=json.loads(content)['answer_units']
        return dict(claims=[dict(answer_id=next(u['answer_id']for u in units if u['text']==text))
            for text in ['North station uses silver tokens.','South station uses copper tokens.']])
    monkeypatch.setattr(ground,'_chat',chat)
    draft=dict(answer='silver and copper',inference={})
    claims,_,_=ground._text_check('Give the token material at North station and South station.',draft,rows)
    assert seen[0]['properties']['claims']['maxItems']==4
    assert len(claims)==2

def test_calculation_does_not_hide_other_requested_source_facts(monkeypatch):
    from backend import local_grounding as ground
    rows=[result('There are 9 packs with 4 items in each pack.'),result('Remaining capacity is 12 slots.')]
    def chat(system,content,schema,**kwargs):
        if system==ground.JUDGE:
            return dict(supported=[True,True],complete=True,reason='Both outputs are supported.',
                requested_parts=[dict(part=p,claim_ids=[1,2],satisfied=True) for p in json.loads(content)['required_parts']])
        data=json.loads(content);units=data['answer_units'];catalog=data['source_catalog']
        texts=[u['text']for u in units]
        assert 'Remaining capacity is 12 slots.' in texts
        choices=[]
        for text in ['Calculated result: 36.','Remaining capacity is 12 slots.']:
            unit=next(u for u in units if u['text']==text)
            evidence=next(c['evidence_id']for c in catalog if ('9 packs' if text.startswith('Calculated') else 'Remaining capacity') in c['quote'])
            choices.append(dict(answer_id=unit['answer_id'],evidence_ids=[evidence]))
        return dict(claims=choices)
    monkeypatch.setattr(ground,'_chat',chat)
    draft=dict(answer='36 items and 12 remaining slots',inference=dict(calculation=dict(expression='9*4',result='36',unit_status='not_applicable')))
    claims,_,_=ground._text_check('Give the total items and remaining capacity.',draft,rows)
    assert len(claims)==2
