from backend.retrieval import _extractive_answer
from backend.schemas import SearchResult


def test_pdf_line_wrap_does_not_remove_negation():
    result = SearchResult(text='Dodder is leafless and cannot\nperform photosynthesis.',
                          source='science.pdf', page=4, score=0.9)
    answer = _extractive_answer('Can leafless dodder perform photosynthesis?', [result])
    assert 'cannot perform photosynthesis' in answer


def test_selected_sentence_cites_original_evidence_position():
    results = [SearchResult(text='A completely unrelated passage about transport.', source='other.pdf', score=0.9),
               SearchResult(text='The maximum upload size is 25 MB.', source='config.pdf', score=0.8)]
    answer = _extractive_answer('What is the maximum upload size?', results)
    assert '25 MB. [2]' in answer
    assert '[1]' not in answer
