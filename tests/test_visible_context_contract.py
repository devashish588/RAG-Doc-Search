from unittest.mock import patch

from backend.interfaces import RetrievalResult
from backend.retrieval import run_search
from backend.schemas import SearchRequest


def test_v1_context_does_not_gain_hidden_adjacent_evidence():
    context = [RetrievalResult(chunk_id='doc:0', source='math.pdf', content='A first passage.',
                               score=0.9, rank=1,
                               metadata={'document_id': 'doc', 'chunk': 0, 'source': 'math.pdf', 'page': 1})]
    with patch('backend.retrieval._fetch_adjacent_chunks') as expand, \
         patch('backend.retrieval.generate_answer', return_value=None):
        result = run_search(SearchRequest(query='What is the square?', top_k=1), retrieval_results=context)
    expand.assert_not_called()
    assert len(result.results) == 1
    assert result.results[0].page == 1
    assert '[2]' not in result.answer
