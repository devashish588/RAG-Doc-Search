import json
from pathlib import Path
import pytest
from PIL import Image
from backend import visual_ingestion as visual

@pytest.fixture
def manifest(tmp_path,monkeypatch):
    monkeypatch.setattr(visual,'DATA_DIR',tmp_path)
    monkeypatch.setattr(visual.local,'DATA_DIR',tmp_path)
    monkeypatch.setenv('LOCAL_INFERENCE_ENABLED','true')
    directory=tmp_path/'pdf_assets/v2/control';directory.mkdir(parents=True)
    asset=directory/'page-1.png';Image.new('RGB',(200,200),'blue').save(asset)
    page=dict(page=1,width=200,height=200,normalized_native_text='Figure 1.1 Work',
        regions=[dict(bbox=[10,40,110,140],native_text='')],page_asset=str(asset),
        evidence_path=str(directory/'page-1.json'),potential_math_layout=False)
    path=directory/'manifest.json'
    path.write_text(json.dumps(dict(document_sha256='sha',summary={},pages=[page])))
    return dict(manifest_path=str(path))

def test_normal_ingestion_creates_hints_but_never_substitutes_them_for_source(manifest,monkeypatch):
    monkeypatch.setattr(visual.local,'rpc',lambda *a,**k:dict(done=True,message={'content':'A cow grazing; animal photograph.'}))
    result=visual.build_hints('doc','book.pdf',manifest)
    assert result['status']=='complete' and result['pages']==1
    records=json.loads((visual.DATA_DIR/'visual_index.json').read_text())
    assert records[0]['native_text']=='Figure 1.1 Work'
    assert 'cow' not in records[0]['native_text']
    assert records[0]['provenance']=='generated_retrieval_hint_not_source_fact'
    assert records[0]['metadata']['document_id']=='doc'

def test_same_image_is_cached_and_reupload_gets_current_document_identity(manifest,monkeypatch):
    calls=[]
    monkeypatch.setattr(visual.local,'rpc',lambda *a,**k:(calls.append(a) or dict(done=True,message={'content':'A cow.'})))
    visual.build_hints('old','book.pdf',manifest)
    visual.build_hints('new','renamed.pdf',manifest)
    assert len(calls)==1
    visual.remove_hints('old')
    rows=json.loads((visual.DATA_DIR/'visual_index.json').read_text())
    assert len(rows)==1 and rows[0]['metadata']['document_id']=='new'

def test_model_outage_is_explicit_and_no_false_hint_is_saved(manifest,monkeypatch):
    def fail(*a,**k):raise OSError('offline')
    monkeypatch.setattr(visual.local,'rpc',fail)
    result=visual.build_hints('doc','book.pdf',manifest)
    assert result['status']=='incomplete' and result['pages']==0 and result['failures']
    assert not (visual.DATA_DIR/'visual_index.json').exists()

def test_incomplete_generation_is_not_cached(manifest,monkeypatch):
    monkeypatch.setattr(visual.local,'rpc',lambda *a,**k:dict(done=True,done_reason='length',message={'content':'partial'}))
    assert visual.build_hints('doc','book.pdf',manifest)['status']=='incomplete'

def test_disabled_local_mode_never_calls_model(manifest,monkeypatch):
    monkeypatch.setenv('LOCAL_INFERENCE_ENABLED','false')
    monkeypatch.setattr(visual.local,'rpc',lambda *a,**k:pytest.fail('No model in disabled mode'))
    assert visual.build_hints('doc','book.pdf',manifest)['status']=='disabled'

def test_manifest_must_belong_to_runtime(manifest,tmp_path):
    with pytest.raises(ValueError,match='outside'):
        visual.build_hints('doc','book.pdf',dict(manifest_path=str(tmp_path/'outside.json')))
