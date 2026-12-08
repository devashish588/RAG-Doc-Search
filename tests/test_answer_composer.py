import json
import pytest
from backend import answer_composer as composer

@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setenv('API_ANSWER_COMPOSITION_ENABLED','true')
    monkeypatch.setenv('API_DOCUMENT_REWRITE_ENABLED','true')
    monkeypatch.setattr(composer.llm,'llm_available',lambda:True)

def test_general_answer_has_notice_and_no_pdf_evidence(setup,monkeypatch):
    monkeypatch.setattr(composer.llm,'generate_answer',lambda *a,**k:'Pressure is force per area. [1]')
    answer,status,info,mode=composer.compose('What is pressure?','No evidence','insufficient_context',{})
    assert status=='answered'and mode=='general_knowledge'
    assert composer.GENERAL_NOTE in answer and '[1]'not in answer
    assert info['grounding']['claims']==[] and info['citations']==[]

def test_inference_failure_does_not_trigger_general_answer(setup,monkeypatch):
    monkeypatch.setattr(composer.llm,'generate_answer',lambda *a,**k:pytest.fail('No fallback on runtime failure'))
    assert composer.compose('Q','Failure','failed',{})[1]=='failed'

@pytest.mark.parametrize('verdict',[None,'bad json','{"supported": false, "complete": true}'])
def test_unchecked_rewrite_preserves_original(setup,monkeypatch,verdict):
    responses=iter(['Cow is Bos taurus. [1]',verdict])
    monkeypatch.setattr(composer.llm,'generate_answer',lambda *a,**k:next(responses))
    info={'grounding_status':'model_checked','grounding':{'claims':[{'attestation':'source_excerpt','evidence':[{'context_index':1,'quote':'Cow: Bos taurus'}]}]}}
    assert composer.compose('Cow name?','Original [1]','answered',info)[0]=='Original [1]'

def test_checked_rewrite_retains_original_and_proofs(setup,monkeypatch):
    responses=iter(['Cow is **Bos taurus**. [1]','{"supported": true, "complete": true}'])
    monkeypatch.setattr(composer.llm,'generate_answer',lambda *a,**k:next(responses))
    info={'grounding_status':'model_checked','grounding':{'claims':[{'attestation':'source_excerpt','evidence':[{'context_index':1,'quote':'Cow: Bos taurus'}]}]}}
    text,_,result,_=composer.compose('Cow name?','Original [1]','answered',info)
    assert text=='Cow is **Bos taurus**. [1]'
    assert result['presentation']['original_answer']=='Original [1]'
    assert result['grounding']==info['grounding']


def test_no_document_payload_without_separate_opt_in(setup,monkeypatch):
    monkeypatch.delenv('API_DOCUMENT_REWRITE_ENABLED',raising=False)
    monkeypatch.setattr(composer.llm,'generate_answer',lambda *a,**k:pytest.fail('PDF content must stay local'))
    assert composer.compose('Q','Source text','answered',{'grounding_status':'model_checked'})[0]=='Source text'


def test_general_api_failure_stays_an_explicit_refusal(setup,monkeypatch):
    monkeypatch.setattr(composer.llm,'generate_answer',lambda *a,**k:None)
    answer,status,info,mode=composer.compose('Pressure?','No supporting evidence','insufficient_context',{})
    assert status=='insufficient_context'and mode is None
    assert 'API answer is unavailable'in answer
    assert info['presentation']['state']=='api_unavailable'
