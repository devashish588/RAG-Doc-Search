"""The frontend source selector must survive API validation in every mode."""
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.mark.parametrize('mode', ['dense', 'sparse', 'hybrid', 'hybrid_rerank'])
def test_ask_passes_source_to_retrievers(mode):
    with patch('backend.api_v1.run_search_dense', return_value=[]) as dense, \
         patch('backend.api_v1.run_search_bm25', return_value=[]) as sparse, \
         patch('backend.api_v1.run_search_hybrid', return_value=[]) as hybrid:
        response = TestClient(app).post('/v1/ask', json={
            'question': 'What is the revenue?',
            'source': 'table.pdf',
            'retrieval_mode': mode,
        })
    assert response.status_code == 200
    called = [retriever for retriever in (dense, sparse, hybrid) if retriever.called]
    assert called
    for retriever in called:
        assert retriever.call_args.kwargs['source'] == 'table.pdf'
    assert response.json()['retrieved_chunks'] == []
