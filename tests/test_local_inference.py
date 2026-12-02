import json
from pathlib import Path

import pytest
from PIL import Image

from backend import local_inference as local
from backend.schemas import SearchResult


@pytest.fixture(autouse=True)
def config(monkeypatch,tmp_path):
    monkeypatch.setenv('LOCAL_INFERENCE_ENABLED','true')
    monkeypatch.setenv('LOCAL_INFERENCE_URL','http://127.0.0.1:11435')
    monkeypatch.delenv('LOCAL_INFERENCE_BATCH_SIZE',raising=False)
    monkeypatch.delenv('LOCAL_INFERENCE_GPU_LAYERS',raising=False)
    monkeypatch.setattr(local,'DATA_DIR',tmp_path)


def result(text='Lotus has fibrous roots.',**meta):
    return SearchResult(text=text,source='book.pdf',page=1,score=.9,
        metadata=dict(document_id='a'*32,document_sha256='sha',page=1,**meta))


def response(**changes):
    answer=dict(sufficient=True,answer='Fibrous roots.',citations=[1],basis='text',calculation='')
    answer.update(changes)
    return dict(done=True,done_reason='stop',message={'content':json.dumps(answer)})


@pytest.mark.parametrize('url',['https://example.com','http://localhost.evil:123','http://192.168.1.2:123',
    'http://user:pass@127.0.0.1:12','http://127.0.0.1:12/path','http://127.0.0.1:12?secret=x','http://127.0.0.1:12#fragment'])
def test_remote_or_ambiguous_endpoint_rejected(monkeypatch,url):
    monkeypatch.setenv('LOCAL_INFERENCE_URL',url)
    with pytest.raises(ValueError):local.endpoint()


def test_cloud_named_model_rejected_before_network():
    with pytest.raises(local.InferenceError,match='Cloud'):
        local.rpc('/api/chat',{'model':'qwen3-vl:235b-cloud'})


def test_memory_profile_is_bounded_and_shared():
    options=local.inference_options()
    assert options['num_batch']==64 and options['num_gpu']==32 and options['num_ctx']==8192


def test_ingestion_releases_only_an_idle_project_model(monkeypatch):
    calls=[]
    monkeypatch.setattr(local,'rpc',lambda *a,**k:calls.append((a,k)))
    assert local.release_idle_model()
    assert calls[0][0]==('/api/generate',{'model':local.model_name(),'keep_alive':0})
    local._LOCK.acquire()
    try:
        assert not local.release_idle_model()
    finally:
        local._LOCK.release()
    assert len(calls)==1


def test_release_outage_never_prevents_document_extraction(monkeypatch):
    def fail(*a,**k):raise OSError('offline')
    monkeypatch.setattr(local,'rpc',fail)
    assert not local.release_idle_model()
    assert local._LOCK.acquire(blocking=False)
    local._LOCK.release()


def test_memory_profile_respects_explicit_cpu_configuration(monkeypatch):
    monkeypatch.setenv('LOCAL_INFERENCE_GPU_LAYERS','0')
    monkeypatch.setenv('LOCAL_INFERENCE_BATCH_SIZE','16')
    options=local.inference_options()
    assert options['num_gpu']==0 and options['num_batch']==16


@pytest.mark.parametrize('errors,expected_calls',[(1,2),(2,2)])
def test_transient_gpu_oom_has_only_one_identical_request_retry(monkeypatch,errors,expected_calls):
    import io
    from types import SimpleNamespace
    from urllib.error import HTTPError
    calls=[]
    def send(req,timeout):
        calls.append((req.full_url,req.data))
        if len(calls)<=errors:raise HTTPError(req.full_url,500,'OOM',{},io.BytesIO(b'{"error":"CUDA error: out of memory"}'))
        return io.BytesIO(json.dumps(response()).encode())
    monkeypatch.setattr(local.request,'build_opener',lambda *a:SimpleNamespace(open=send))
    monkeypatch.setattr(local.time,'sleep',lambda seconds:None)
    if errors==2:
        with pytest.raises(HTTPError):local.rpc('/api/chat',{'model':'local'})
    else:
        data=local.rpc('/api/chat',{'model':'local'})
        assert data['_local_transport']['attempts']==2
    assert len(calls)==expected_calls and calls[0]==calls[1]


def test_unrelated_server_error_is_not_silently_retried(monkeypatch):
    import io
    from types import SimpleNamespace
    from urllib.error import HTTPError
    calls=[]
    def send(req,timeout):
        calls.append(req.full_url)
        raise HTTPError(req.full_url,500,'Error',{},io.BytesIO(b'{"error":"Malformed grammar"}'))
    monkeypatch.setattr(local.request,'build_opener',lambda *a:SimpleNamespace(open=send))
    with pytest.raises(HTTPError):local.rpc('/api/chat',{'model':'local'})
    assert len(calls)==1


@pytest.mark.parametrize('expression,expected',[('5**4','625'),('gcd(15,45,105)','15'),
    ('lcm(15,45,105)','315'),('(3/7)**4','81/2401'),('2**8','256'),('-3+7','4')])
def test_exact_bounded_calculations(expression,expected):
    assert local.calculate(expression)==expected


@pytest.mark.parametrize('expression',['__import__("os")','open("file")','x+1','2**10000','1/0',
    'sum([1,2])','gcd(1/2,3)','(lambda:1)()','2<<100','"text"'])
def test_unsupported_calculations_fail(expression):
    with pytest.raises((ValueError,ZeroDivisionError)):local.calculate(expression)


def test_text_generation_is_not_extraction_or_verified(monkeypatch):
    monkeypatch.setattr(local,'rpc',lambda *a,**k:response())
    value=local.answer('What roots does lotus have?',[result()])
    assert value['status']=='answered' and value['mode']=='local_generated'
    assert value['answer']=='Fibrous roots. [1]'
    assert value['inference']['grounding_status']=='not_semantically_verified'


def test_no_context_never_calls_model(monkeypatch):
    monkeypatch.setattr(local,'rpc',lambda *a,**k:pytest.fail('No evidence should not call model'))
    assert local.answer('Question',[])['status']=='insufficient_context'


def test_large_retrieval_pool_is_not_an_unbounded_model_prompt(monkeypatch):
    seen=[]
    def fake(path,payload,**kwargs):
        seen.append(payload)
        return response()
    monkeypatch.setattr(local,'rpc',fake)
    rows=[result('Lotus has fibrous roots. '+('context '*150)) for _ in range(50)]
    value=local.answer('What roots does lotus have?',rows)
    assert value['status']=='answered'
    prompt=seen[0]['messages'][1]['content']
    assert '[5]' in prompt and '[6]' not in prompt
    assert value['inference']['input_limits']['omitted_context_indexes']==list(range(6,51))


def test_model_cannot_cite_a_context_omitted_from_its_input(monkeypatch):
    monkeypatch.setattr(local,'rpc',lambda *a,**k:response(citations=[50]))
    assert local.answer('What roots does lotus have?',[result() for _ in range(50)])['status']=='failed'


def test_unicode_question_that_leaves_no_source_budget_fails_before_rpc(monkeypatch):
    monkeypatch.setattr(local,'rpc',lambda *a,**k:pytest.fail('Over-budget prompt must not reach the model'))
    value=local.answer('\U0001f600'*2000,[result()])
    assert value['status']=='failed' and 'budget' in value['answer'].lower()


def test_model_abstention_is_preserved(monkeypatch):
    monkeypatch.setattr(local,'rpc',lambda *a,**k:response(sufficient=False,answer='No telephone number is provided.',citations=[]))
    value=local.answer('Telephone number?',[result()])
    assert value['status']=='insufficient_context' and value['mode']=='local_abstained'


def test_abstention_reason_cannot_smuggle_an_unchecked_fact(monkeypatch):
    monkeypatch.setattr(local,'rpc',lambda *a,**k:response(sufficient=False,
        answer='Not enough evidence, but the private archive code is INVENTED-99.',citations=[]))
    value=local.answer('What is the archive code?',[result('No archive information is supplied.')])
    assert value['status']=='insufficient_context'
    assert 'INVENTED-99' not in value['answer']


@pytest.mark.parametrize('change',[{'citations':[99]},{'citations':[True]},{'citations':[]},
    {'answer':''},{'sufficient':'yes'},{'basis':'unknown'},{'basis':'visual'}])
def test_bad_or_unsupported_answer_fails_without_extractive_fallback(monkeypatch,change):
    monkeypatch.setattr(local,'rpc',lambda *a,**k:response(**change))
    value=local.answer('Question',[result()])
    assert value['status']=='failed' and value['mode']=='inference_failed'


def test_connection_failure_is_visible(monkeypatch):
    def fail(*args,**kwargs):raise TimeoutError('local model timeout')
    monkeypatch.setattr(local,'rpc',fail)
    value=local.answer('Question',[result()])
    assert value['status']=='failed' and 'timeout' in value['inference']['error']


def test_incomplete_response_is_not_success(monkeypatch):
    monkeypatch.setattr(local,'rpc',lambda *a,**k:dict(response(),done_reason='length'))
    assert local.answer('Question',[result()])['status']=='failed'


def test_calculation_requires_source_operands(monkeypatch):
    monkeypatch.setattr(local,'rpc',lambda *a,**k:response(basis='calculation',calculation='gcd(15,45,105)'))
    value=local.answer('Calculate HCF',[result('Find HCF of 15, 45 and 105.')])
    assert value['inference']['calculation']['result']=='15'
    assert local.answer('Calculate HCF',[result('Unrelated text')])['status']=='failed'


def test_page_images_and_source_indexes_are_sent_together(monkeypatch,tmp_path):
    asset=tmp_path/'pdf_assets/v2/sha/page-1.png'
    asset.parent.mkdir(parents=True)
    Image.new('RGB',(20,20),'red').save(asset)
    seen=[]
    def fake(path,payload,**kwargs):
        seen.append(payload)
        return response(answer='55 quintals.',basis='visual')
    monkeypatch.setattr(local,'rpc',fake)
    value=local.answer('Read the graph',[result(page_asset=str(asset))])
    assert value['mode']=='local_vision'
    assert seen[0]['messages'][1]['images']
    assert value['inference']['visual_evidence'][0]['context_index']==1
    assert value['inference']['visual_evidence'][0]['url'].endswith('/assets/page-1.png')


def test_outside_asset_cannot_be_sent(monkeypatch,tmp_path):
    outside=tmp_path/'outside.png'
    Image.new('RGB',(20,20)).save(outside)
    monkeypatch.setattr(local,'rpc',lambda *a,**k:pytest.fail('Outside image must not be sent'))
    assert local.answer('Read graph',[result(page_asset=str(outside))])['status']=='failed'


def test_visual_retrieval_respects_filter_and_limit(monkeypatch,tmp_path):
    from backend import visual_retrieval
    monkeypatch.setattr(visual_retrieval,'DATA_DIR',tmp_path)
    from backend import ingestion
    monkeypatch.setattr(ingestion,'get_document_status',lambda identifier: {'status':'complete'})
    rows=[]
    for source in ('book.pdf','other.pdf'):
        rows.append(dict(source=source,image_sha256=source,description='A photograph of an animal cow.',
            native_text='Original page text',metadata=dict(page=1,document_sha256=source,document_id='a'*32)))
    (tmp_path/'visual_index.json').write_text(json.dumps(rows))
    values=visual_retrieval.enrich_results('Which animal is in the photo?',[],'book.pdf',1)
    assert len(values)==1 and values[0].source=='book.pdf'
    assert values[0].metadata['visual_retrieval']=='generated_description_hint'
    assert values[0].text=='Original page text'


@pytest.mark.parametrize('status',['answered','failed','insufficient_context'])
def test_local_api_status_is_not_overridden_by_text_similarity(monkeypatch,status):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from backend import api_v1
    from backend.interfaces import RetrievalResult
    from backend.schemas import SearchResponse
    rr=RetrievalResult(chunk_id='doc:0',score=.8,rank=1,source='book.pdf',content='Source evidence',
        metadata=dict(document_id='doc',chunk=0,page=1))
    monkeypatch.setattr(api_v1,'run_search_dense',lambda **kw:[rr])
    monkeypatch.setattr(api_v1,'run_search',lambda *a,**kw:SearchResponse(query='Question',answer='Source-linked result [1]',
        results=[result()],latency_ms=1,answer_mode='inference_failed' if status=='failed' else 'local_generated',
        inference_status=status,inference=dict(model='local',basis='text',citations=[1],grounding_status='not_semantically_verified')))
    monkeypatch.setattr(api_v1,'get_verifier',lambda:pytest.fail('Text verifier must not judge local image evidence'))
    app=FastAPI()
    app.include_router(api_v1.router)
    with TestClient(app) as client:
        data=client.post('/v1/ask',json={'question':'Question'}).json()
    assert data['status']==status
    assert data['confidence'] is None and data['grounding_metrics'] is None
    assert (len(data['citations'])==1)==(status=='answered')
    if data['citations']:assert data['citations'][0]['verdict']=='unverified'


def test_local_failure_does_not_call_legacy_extractive_answer(monkeypatch):
    from backend import retrieval,visual_retrieval
    from backend.interfaces import RetrievalResult
    from backend.schemas import SearchRequest
    monkeypatch.setattr(visual_retrieval,'enrich_results',lambda q,r,s,k:r)
    monkeypatch.setattr(local,'answer',lambda *a:dict(answer='Model timeout',mode='inference_failed',status='failed',inference={'error':'timeout'}))
    monkeypatch.setattr(retrieval,'_answer',lambda *a:pytest.fail('Configured local failure must not silently fall back'))
    rr=RetrievalResult(chunk_id='doc:0',score=.8,rank=1,source='book.pdf',content='Evidence',metadata=dict(source='book.pdf',page=1))
    value=retrieval.run_search(SearchRequest(query='Question'),[rr])
    assert value.answer_mode=='inference_failed' and value.inference_status=='failed'


def test_visual_citation_must_reference_attached_page(monkeypatch,tmp_path):
    asset=tmp_path/'pdf_assets/v2/sha/page-1.png'
    asset.parent.mkdir(parents=True)
    Image.new('RGB',(20,20)).save(asset)
    monkeypatch.setattr(local,'rpc',lambda *a,**k:response(basis='visual',citations=[2]))
    value=local.answer('Read graph',[result(page_asset=str(asset)),result('Other textual evidence')])
    assert value['status']=='failed' and 'does not cite' in value['inference']['error']


def test_bounded_context_is_explicit(monkeypatch):
    seen=[]
    def fake(path,payload,**kwargs):
        seen.append(payload)
        return response()
    monkeypatch.setattr(local,'rpc',fake)
    value=local.answer('Question',[result('x'*1500)])
    assert value['inference']['input_limits']['truncated_context_indexes']==[1]
    assert seen[0]['options']['num_ctx']==8192
    assert seen[0]['options']['num_batch']==64
    assert seen[0]['options']['num_gpu']==32
    assert seen[0]['options']['use_mmap'] is True


def test_ocr_page_requests_original_pixels():
    assert local.needs_images('What is stated?', [result(extraction_method='ocr_rotated')])


def test_visual_hint_for_deleted_document_is_not_retrieved(monkeypatch,tmp_path):
    from backend import visual_retrieval,ingestion
    monkeypatch.setattr(visual_retrieval,'DATA_DIR',tmp_path)
    monkeypatch.setattr(ingestion,'get_document_status',lambda identifier: None)
    record=dict(source='deleted.pdf',image_sha256='sha',description='animal cow photograph',
        native_text='Deleted source',metadata=dict(page=1,document_id='deleted'))
    (tmp_path/'visual_index.json').write_text(json.dumps([record]))
    assert visual_retrieval.enrich_results('Which animal is in the photograph?',[],None,5)==[]


def test_table_question_uses_auditable_crop(monkeypatch,tmp_path):
    folder=tmp_path/'pdf_assets/v2/sha';folder.mkdir(parents=True)
    page=folder/'page-1.png';crop=folder/'page-1-table-0.png'
    Image.new('RGB',(100,100),'white').save(page)
    Image.new('RGB',(80,40),'blue').save(crop)
    sidecar=folder/'page-1.json'
    sidecar.write_text(json.dumps(dict(width=100,height=100,tables=[dict(asset=str(crop),bbox=[10,20,90,60],headers=['Quantity'],rows=[])],regions=[])))
    monkeypatch.setattr(local,'rpc',lambda *a,**k:response(basis='visual'))
    value=local.answer('Read the quantity table',[result(page_asset=str(page),evidence_path=str(sidecar))])
    ref=value['inference']['visual_evidence'][0]
    assert ref['bbox']==[10,20,90,60]
    assert ref['url'].endswith('/page-1-table-0.png')


def test_expression_is_computed_even_if_model_mislabels_basis(monkeypatch):
    monkeypatch.setattr(local,'rpc',lambda *a,**k:response(answer='5**4',basis='text',calculation='5**4'))
    value=local.answer('Compute',[result('5 raised to power 4')])
    assert value['inference']['calculation']['result']=='625'
    assert value['inference']['model_reported_basis']=='text'
    assert value['inference']['basis']=='calculation'


def test_calculation_keeps_separate_explanation(monkeypatch):
    monkeypatch.setattr(local,'rpc',lambda *a,**k:response(basis='calculation',calculation='6**4',explanation='The exponent is neither 2 nor 3.'))
    value=local.answer('Compute and classify',[result('6 raised to power 4')])
    assert '1296' in value['answer'] and 'neither 2 nor 3' in value['answer']


def test_symbolic_formula_disables_numeric_expression(monkeypatch):
    seen=[]
    def fake(path,payload,**kwargs):
        seen.append(payload)
        return response(answer='Area = length times breadth.')
    monkeypatch.setattr(local,'rpc',fake)
    assert local.answer('What is the formula for rectangle area?',[result('Area = length times breadth.')])['status']=='answered'
    assert seen[0]['format']['properties']['calculation']['enum']==['']


def test_figure_number_can_retrieve_page_without_caption_word_overlap(monkeypatch,tmp_path):
    from backend import visual_retrieval,ingestion
    monkeypatch.setattr(visual_retrieval,'DATA_DIR',tmp_path)
    monkeypatch.setattr(ingestion,'get_document_status',lambda identifier: {'status':'complete'})
    row=dict(source='book.pdf',image_sha256='sha',description='A route with two distances.',native_text='8.4 Travel route',metadata=dict(page=4,document_id='doc'))
    (tmp_path/'visual_index.json').write_text(json.dumps([row]))
    results=visual_retrieval.enrich_results('In figure 8.4, what is marked on BC?',[],'book.pdf',5)
    assert results and results[0].page==4


def test_animal_question_attaches_large_original_raster_crops(monkeypatch,tmp_path):
    folder=tmp_path/'pdf_assets/v2/sha';folder.mkdir(parents=True)
    page=folder/'page-1.png';Image.new('RGB',(100,100)).save(page)
    regions=[]
    for number,color in [(1,'red'),(2,'blue')]:
        asset=folder/f'page-1-region-{number}.png';Image.new('RGB',(80,50),color).save(asset)
        regions.append(dict(kind='image',bbox=[10,20,90,80],asset=str(asset)))
    sidecar=folder/'page-1.json';sidecar.write_text(json.dumps(dict(width=100,height=100,regions=regions,tables=[])))
    monkeypatch.setattr(local,'rpc',lambda *a,**k:response(basis='visual'))
    value=local.answer('Which animal is shown?',[result(page_asset=str(page),evidence_path=str(sidecar))])
    refs=value['inference']['visual_evidence']
    assert len(refs)==2 and all('-region-' in ref['url'] and ref['context_index']==1 for ref in refs)


def test_visual_hint_does_not_replace_retrieved_table_rows(monkeypatch,tmp_path):
    from backend import visual_retrieval,ingestion
    monkeypatch.setattr(visual_retrieval,'DATA_DIR',tmp_path)
    monkeypatch.setattr(ingestion,'get_document_status',lambda identifier: {'status':'complete'})
    row=dict(source='book.pdf',image_sha256='sha',description='Plant adaptation chart',native_text='Page introduction only.',metadata=dict(page=1,document_id='doc',document_sha256='sha'))
    (tmp_path/'visual_index.json').write_text(json.dumps([row]))
    original=[result('Table row: Plant A; root fibrous',chunk=0),result('Table row: Plant B; root blank',chunk=1)]
    values=visual_retrieval.enrich_results('Read the plant adaptation chart',original,'book.pdf',5)
    assert [r.text for r in values]==[r.text for r in original]


def test_lcm_uses_original_source_inputs(monkeypatch):
    monkeypatch.setattr(local,'rpc',lambda *a,**k:response(basis='calculation',calculation='2*3*7'))
    value=local.answer('What is the LCM of 6, 14 and 21 in the example?',[result('Find the LCM of 6, 14 and 21.')])
    assert value['status']=='answered' and value['inference']['calculation']['expression']=='lcm(6,14,21)'
    assert value['inference']['calculation']['result']=='42'
    assert local.answer('What is the LCM of 6, 14 and 21?',[result('Only 6 and 14 are supplied.')])['status']=='failed'


def test_printed_graph_reading_disables_arithmetic(monkeypatch):
    seen=[]
    def fake(path,payload,**kwargs):seen.append(payload);return response(answer='45 quintals')
    monkeypatch.setattr(local,'rpc',fake)
    local.answer('According to the graph how many quintals were produced in 2018?',[result()])
    assert seen[0]['format']['properties']['calculation']['enum']==['']


def test_image_only_reader_cites_supplied_image_context(monkeypatch,tmp_path):
    asset=tmp_path/'pdf_assets/v2/sha/page-1.png';asset.parent.mkdir(parents=True)
    Image.new('RGB',(40,40)).save(asset)
    seen=[]
    def fake(path,payload,**kwargs):
        seen.append(payload)
        return dict(done=True,message={'content':json.dumps(dict(answer='27',sufficient=True))})
    monkeypatch.setattr(local,'rpc',fake)
    value=local.answer('Read the graph value',[result('NOISY OCR 2700',page_asset=str(asset))])
    assert seen[0]['messages'][1]['content']=='Read the graph value'
    assert set(seen[0]['format']['properties'])=={'answer','sufficient'}
    assert value['inference']['citations']==[1]
    assert value['inference']['citation_assignment']=='attached_image_contexts'
    assert value['inference']['evidence_mode']=='image_only'


@pytest.mark.parametrize('question,source,expected',[('What is the value of 13 raised to the third power?','The source uses base 13 and exponent 3.','2197'),('Calculate six to the power five.','The source example uses base 6 and exponent 5.','7776')])
def test_power_value_request_is_evaluated_from_original_inputs(monkeypatch,question,source,expected):
    monkeypatch.setattr(local,'rpc',lambda *a,**k:response(answer='Repeated power expression only.'))
    value=local.answer(question,[result(source)])
    assert value['status']=='answered' and value['inference']['calculation']['result']==expected


def test_joint_graph_selects_combined_region(monkeypatch,tmp_path):
    folder=tmp_path/'pdf_assets/v2/sha';folder.mkdir(parents=True)
    full=folder/'page-1.png';Image.new('RGB',(200,200)).save(full)
    regions=[]
    for number,bbox,text in [(1,[0,0,70,70],'axis 2018'),(2,[0,80,180,190],'axis legend First Second')]:
        path=folder/f'page-1-region-{number}.png';Image.new('RGB',(50,50),(number*80,0,0)).save(path)
        regions.append(dict(kind='vector',bbox=bbox,native_text=text,asset=str(path)))
    sidecar=folder/'page-1.json';sidecar.write_text(json.dumps(dict(width=200,height=200,regions=regions,tables=[])))
    _,refs=local._evidence_images('According to the joint graph who produced more in 2018?',[result(page_asset=str(full),evidence_path=str(sidecar))])
    assert refs[0]['url'].endswith('region-2.png')


def test_machine_abstention_flag_is_displayed_as_plain_language(monkeypatch):
    monkeypatch.setattr(local,'rpc',lambda *a,**k:response(sufficient=False,answer='sufficient=false',citations=[]))
    value=local.answer('Missing question',[result()])
    assert value['status']=='insufficient_context' and 'does not provide' in value['answer']
    assert value['inference']['model_abstention']=='sufficient=false'


def test_diagram_reader_uses_labels_from_exact_attached_region(monkeypatch,tmp_path):
    folder=tmp_path/'pdf_assets/v2/sha';folder.mkdir(parents=True)
    asset=folder/'page-1-region-1.png';Image.new('RGB',(90,50)).save(asset)
    sidecar=folder/'page-1.json';sidecar.write_text(json.dumps(dict(width=100,height=100,tables=[],regions=[dict(kind='vector',bbox=[0,0,90,50],asset=str(asset),native_text='A B 12 minutes')])))
    seen=[]
    def fake(path,payload,**kwargs):seen.append(payload);return dict(done=True,message={'content':json.dumps(dict(answer='12 minutes',sufficient=True))})
    monkeypatch.setattr(local,'rpc',fake)
    local.answer('In figure 8.1 what time is marked on segment AB?',[result('UNRELATED PASSAGE',page_asset=str(asset),evidence_path=str(sidecar))])
    assert 'A B 12 minutes' in seen[0]['messages'][1]['content']
    assert 'UNRELATED PASSAGE' not in seen[0]['messages'][1]['content']


def test_decimal_measurement_is_not_a_figure_caption(monkeypatch,tmp_path):
    from backend import visual_retrieval,ingestion
    monkeypatch.setattr(visual_retrieval,'DATA_DIR',tmp_path)
    monkeypatch.setattr(ingestion,'get_document_status',lambda identifier: {'status':'complete'})
    rows=[dict(source='book.pdf',image_sha256='decimal',description='Minutes marked on segment BC.',native_text='Cube side 8.4 m.',metadata=dict(page=9,document_id='doc',document_sha256='sha')),dict(source='book.pdf',image_sha256='figure',description='Route diagram.',native_text='8.4 Travel route',metadata=dict(page=2,document_id='doc',document_sha256='sha'))]
    (tmp_path/'visual_index.json').write_text(json.dumps(rows))
    values=visual_retrieval.enrich_results('In figure 8.4 how many minutes are marked on segment BC?',[],'book.pdf',5)
    assert values[0].page==2


def test_geometric_construction_question_uses_visual_route():
    assert local.visual_question('In the construction example for triangle PQR, what is the length of side PQ?')


def test_calculation_preserves_unit_from_cited_result(monkeypatch):
    monkeypatch.setattr(local,'rpc',lambda *a,**k:response(basis='calculation',calculation='9**2'))
    value=local.answer('Calculate the total distance.',[result('For 9 raised to power 2 the distance is 81 cm.')])
    assert '81 cm' in value['answer'] and value['inference']['calculation']['unit']=='cm'


def test_conflicting_printed_units_are_not_guessed(monkeypatch):
    monkeypatch.setattr(local,'rpc',lambda *a,**k:response(basis='calculation',calculation='9**2'))
    value=local.answer('Calculate the total distance.',[result('9 raised to power 2. One route is 81 cm and another is 81 m.')])
    assert value['inference']['calculation']['unit_status']=='ambiguous'
    assert 'unit' not in value['inference']['calculation']
