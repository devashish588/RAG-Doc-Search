from unittest.mock import patch

from backend.retrieval import _answer
from backend.schemas import SearchResult


def test_answer_mode_reports_actual_generation_outcome():
    context = [SearchResult(text='Maximum upload size is 25 MB.', source='config.txt', score=0.9)]
    with patch('backend.retrieval.generate_answer', return_value=None):
        answer, mode = _answer('What is the maximum upload size?', context)
    assert mode == 'extractive'
    assert '25 MB' in answer
    with patch('backend.retrieval.generate_answer', return_value='The limit is 25 MB. [1]'):
        answer, mode = _answer('What is the maximum upload size?', context)
    assert mode == 'generated'
    assert answer == 'The limit is 25 MB. [1]'


def test_no_context_and_context_only_are_distinct():
    assert _answer('Unknown?', [])[1] == 'no_context'
    context = [SearchResult(text='A passage discussing birds.', source='birds.txt', score=0.9)]
    with patch('backend.retrieval.generate_answer', return_value=None):
        assert _answer('What is the capital of France?', context)[1] == 'context_only'
