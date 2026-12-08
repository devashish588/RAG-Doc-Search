from pathlib import Path

from backend import ingestion


def test_registry_restores_complete_and_interrupted_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(ingestion, '_REGISTRY_PATH', tmp_path / 'registry.json')
    monkeypatch.setattr(ingestion, '_DOCS', {})
    ingestion.register_document('finished', 'a.pdf', Path('a.pdf'), 'hash-a')
    ingestion._update('finished', status='complete', chunks_indexed=3)
    ingestion.register_document('interrupted', 'b.pdf', Path('b.pdf'), 'hash-b')
    ingestion._update('interrupted', status='indexing')
    ingestion._DOCS.clear()
    ingestion.restore_document_registry()
    assert ingestion.get_document_status('finished')['status'] == 'complete'
    assert ingestion.get_document_status('finished')['chunks_indexed'] == 3
    assert ingestion.get_document_status('interrupted')['status'] == 'failed'
    assert 'restart' in ingestion.get_document_status('interrupted')['error']


def test_deleted_record_does_not_return_after_restore(tmp_path, monkeypatch):
    monkeypatch.setattr(ingestion, '_REGISTRY_PATH', tmp_path / 'registry.json')
    monkeypatch.setattr(ingestion, '_DOCS', {})
    monkeypatch.setattr(ingestion, 'delete_by_document', lambda _: 0)
    monkeypatch.setattr(ingestion, '_remove_from_bm25', lambda _: None)
    ingestion.register_document('deleted', 'a.pdf', tmp_path / 'a.pdf')
    ingestion.delete_document('deleted')
    ingestion.restore_document_registry()
    assert ingestion.get_document_status('deleted') is None
