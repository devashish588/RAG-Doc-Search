"""Independent fixtures for notation, source-unit and image selection recovery."""
import hashlib
import json

import pytest
from PIL import Image

from backend import local_inference as local,local_grounding as ground
from backend.schemas import SearchResult


@pytest.mark.parametrize('raw,expected',[
    ('7^5 / 7^3','49'),('2^3^2','512'),('−3 × 8 + 12 ÷ 4','-21'),
    ('(1.5)^2','9/4')])
def test_model_math_notation_is_normalized_before_bounded_arithmetic(raw,expected):
    expression=local.normalize_calculation(raw)
    assert local.calculate(expression)==expected


def test_normalized_model_math_does_not_need_a_second_generation(monkeypatch):
    calls=[]
    def rpc(*args,**kwargs):
        calls.append(1)
        return dict(done=True,message=dict(content=json.dumps(dict(answer='25',sufficient=True,
            citations=[1],basis='calculation',calculation='6.25 × 4',explanation=''))))
    monkeypatch.setattr(local,'rpc',rpc)
    rows=[SearchResult(text='The rate is 6.25 for 4 periods.',source='guide',score=1)]
    answer=local.answer('Calculate the product.',rows)
    assert answer['status']=='answered' and answer['inference']['calculation']['result']=='25'
    assert len(calls)==1 and answer['inference']['generation_attempts']==1
    assert answer['inference']['expression_normalization']['original']=='6.25 × 4'


@pytest.mark.parametrize('raw',['__import__("os")','open("file")','2 << 9','a^2','2^10000','percent(percent(4))'])
def test_notation_normalization_cannot_authorize_model_code(raw):
    with pytest.raises((ValueError,SyntaxError)):
        local.calculate(local.normalize_calculation(raw))


@pytest.mark.parametrize('question',[
    'How many more blue tickets were sold on Sunday than Saturday?',
    'How much less water did Tank B hold than Tank A?',
    'What is the difference between the two recorded amounts?',
    'What is the greatest quantity in the graph?'])
def test_implicit_arithmetic_and_comparison_intents(question):
    if 'greatest' in question:
        from backend.chart_evidence import comparison_request
        assert comparison_request(question)
    else:assert local.calculation_question(question)


@pytest.mark.parametrize('question',['What is this method called?','Which value is the base?',
    'What is the formula for speed?','What is shown in the photograph?'])
def test_factual_questions_do_not_gain_calculation_permission(question):
    assert not local.calculation_question(question)


def test_paragraph_boundaries_do_not_attach_a_diagram_label_to_the_next_example():
    text='Index\n8\nBase\n2\n\nExample: 5 to power 4.\nIn this example, 5 is the base and 4 is the index.'
    units=ground.source_answer_units(text)
    assert not any('Base 2 Example' in u for u in units)
    assert any('5 is the base and 4 is the index.' in u for u in units)


def test_long_table_row_exposes_contiguous_key_to_value_proofs():
    text=('Archive explanation. Table 2, row 3. Record: Cedar; '+
        '; '.join(f'Extended multilingual field {i}: unchanged' for i in range(10))+
        '; Receipt: ZX-809; Withdrawn: 450; Deposited: [blank]; Balance: 7650')
    assert len(text)>350
    units=ground.source_answer_units(text)
    assert any('Receipt: ZX-809' in u and 'Balance: 7650' in u and len(u)<=350 for u in units)
    assert all(ground.normalize(u) in ground.normalize(text) for u in units)


def test_duplicate_answer_ids_do_not_duplicate_claims_or_proof_budget():
    units=[dict(answer_id='a1',text='Archive holds 12 records.',evidence_ids=['p'])]
    claims=ground.resolve_answer_ids([dict(answer_id='a1'),dict(answer_id='a1')],units)
    assert len(claims)==1


def test_image_subject_is_ranked_before_the_attachment_limit(tmp_path,monkeypatch):
    root=tmp_path/'pdf_assets/v2/fixture';root.mkdir(parents=True)
    rows=[]
    for i,(text,color) in enumerate([('A diagram of frictional forces.','red'),
                                   ('A cooling loop diagram with a coolant valve.','blue')],1):
        path=root/f'page-{i}.png';Image.new('RGB',(30,30),color).save(path)
        rows.append(SearchResult(text=text,source='guide',page=i,score=1,
            metadata=dict(document_id='fixture',page_asset=str(path))))
    monkeypatch.setattr(local,'DATA_DIR',tmp_path)
    _,refs=local._evidence_images('Which valve is labelled in the cooling loop diagram?',rows)
    assert refs[0]['context_index']==2 and refs[0]['page']==2
    assert refs[0]['sha256']==hashlib.sha256((root/'page-2.png').read_bytes()).hexdigest()


@pytest.mark.parametrize('answer',['3.7','3.7 years','3.7 years old','The tree is 3.7 years old'])
def test_a_figure_number_alone_does_not_prove_an_object_measurement(answer):
    row=SearchResult(text='Figure 3.7. A cedar tree.',source='guide',page=1,score=1)
    assert ground.figure_label_error('What is the exact age of the tree in Figure 3.7?',answer,[row])
    row.text='Figure 3.7. The measured height is 3.7 metres.'
    assert ground.figure_label_error('What height is measured in Figure 3.7?','3.7 metres',[row]) is None


def test_retained_ocr_cache_keys_do_not_open_an_excluded_document(tmp_path):
    from evals.pdf_phase8_four_pdf.prepare import retained_ocr_keys
    assets=tmp_path/'pdf_assets/v2/retained';assets.mkdir(parents=True)
    image=assets/'region.png';image.write_bytes(b'retained source region')
    (assets/'page-1.json').write_text(json.dumps(dict(regions=[
        dict(ocr_status='complete',asset=str(image)),
        dict(ocr_status='skipped',asset='not-an-OCR-region')])) )
    excluded=tmp_path/'pdf_assets/v2/excluded';excluded.mkdir()
    (excluded/'page-1.json').write_text('This must never be opened as evidence.')
    assert retained_ocr_keys(tmp_path,[dict(content_hash='retained')])=={
        hashlib.sha256(image.read_bytes()).hexdigest()+'.json'}


def test_ocr_cache_reuse_rejects_assets_outside_the_retained_document(tmp_path):
    from evals.pdf_phase8_four_pdf.prepare import retained_ocr_keys
    assets=tmp_path/'pdf_assets/v2/retained';assets.mkdir(parents=True)
    (assets/'page-1.json').write_text(json.dumps(dict(regions=[
        dict(ocr_status='complete',asset=str(tmp_path/'unrelated.png'))])))
    with pytest.raises(AssertionError):retained_ocr_keys(tmp_path,[dict(content_hash='retained')])
