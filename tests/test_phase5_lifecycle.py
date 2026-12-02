"""Fresh-upload lifecycle contracts without touching the development corpus."""
import pytest
from backend import ingestion

@pytest.fixture
def registry(monkeypatch, tmp_path):
    monkeypatch.setattr(ingestion, '_DOCS', {})
    monkeypatch.setattr(ingestion, '_REGISTRY_PATH', tmp_path/'registry.json')
    ingestion.register_document('control', 'control.pdf', tmp_path/'control.pdf', 'same-bytes')

@pytest.mark.parametrize('status', ['queued','processing','indexing','complete','indexed'])
def test_same_bytes_cannot_be_uploaded_again_while_present(registry, status):
    ingestion._update('control', status=status)
    assert ingestion.find_active_duplicate('same-bytes')['document_id']=='control'

def test_failed_upload_can_be_retried(registry):
    ingestion._update('control', status='failed')
    assert ingestion.find_active_duplicate('same-bytes') is None

def test_different_bytes_with_same_filename_are_not_duplicates(registry):
    assert ingestion.find_active_duplicate('different-bytes') is None

@pytest.mark.parametrize('status',['queued','processing','indexing'])
def test_user_delete_cannot_leave_late_worker_writes(registry,status,monkeypatch):
    from backend.api_errors import APIError
    ingestion._update('control',status=status)
    monkeypatch.setattr(ingestion,'delete_by_document',lambda *a:pytest.fail('Active index must remain intact'))
    with pytest.raises(APIError) as exc:
        ingestion.delete_idle_document('control')
    assert exc.value.status_code==409
    assert ingestion.get_document_status('control') is not None

def test_completed_delete_allows_reupload(registry,monkeypatch):
    ingestion._update('control',status='complete')
    monkeypatch.setattr(ingestion,'delete_by_document',lambda *a:1)
    monkeypatch.setattr(ingestion,'_remove_from_bm25',lambda *a:None)
    assert ingestion.delete_idle_document('control')['deleted_chunks']==1
    assert ingestion.find_active_duplicate('same-bytes') is None
