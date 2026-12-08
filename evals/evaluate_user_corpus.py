"""Live RAG diagnostic. Keyword checks are screening, not semantic grading."""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import httpx

from audit_user_pdfs import NAMES, OUTPUT


def contains_groups(text, groups):
    text = ' '.join(text.lower().split())
    return bool(groups) and all(any(term.lower() in text for term in group) for group in groups)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', default='baseline')
    parser.add_argument('--mode', default='hybrid')
    args = parser.parse_args()
    questions = json.loads((Path(__file__).parent / 'user_pdf_questions.json').read_text())
    results = []
    with httpx.Client(base_url='http://127.0.0.1:9826', timeout=120) as client:
        health = client.get('/health')
        health.raise_for_status()
        if health.json().get('answer_model') is not None:
            raise RuntimeError('Corpus evaluation requires remote generation disabled; /health advertises an answer model.')
        for question in questions:
            source = NAMES[question['file'] - 1]
            started = time.monotonic()
            try:
                response = client.post('/v1/ask', json={'question': question['question'], 'source': source,
                                       'retrieval_mode': args.mode, 'top_k_fused': 5})
                if response.status_code == 429:
                    time.sleep(10)
                    response = client.post('/v1/ask', json={'question': question['question'], 'source': source,
                                           'retrieval_mode': args.mode, 'top_k_fused': 5})
                data = response.json()
                chunks = data.get('retrieved_chunks', [])
                result = {**question, 'source': source, 'http_status': response.status_code,
                          'latency_seconds': round(time.monotonic() - started, 3), 'response': data,
                          'expected_page_retrieved': any(c.get('page') == question['page'] for c in chunks) if question['page'] else None,
                          'answer_contains_expected_terms': contains_groups(data.get('answer', ''), question['expected']),
                          'retrieval_contains_expected_terms': contains_groups(' '.join(c['text'] for c in chunks), question['expected']),
                          'source_leakage': any(c['source'] != source for c in chunks)}
            except Exception as exc:
                result = {**question, 'error': str(exc)}
            results.append(result)
            (OUTPUT / f'{args.label}_{args.mode}_results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
            print(json.dumps({k: v for k, v in result.items() if k not in {'response', 'expected', 'question'}}), flush=True)
    answerable = [r for r in results if r['kind'] != 'unanswerable']
    negative = [r for r in results if r['kind'] == 'unanswerable']
    summary = {'label': args.label, 'mode': args.mode, 'questions': len(results),
               'http_statuses': dict(Counter(str(r.get('http_status', 'error')) for r in results)),
               'answerable_questions': len(answerable),
               'expected_page_hits': sum(bool(r.get('expected_page_retrieved')) for r in answerable),
               'answer_keyword_hits': sum(bool(r.get('answer_contains_expected_terms')) for r in answerable),
               'retrieval_keyword_hits': sum(bool(r.get('retrieval_contains_expected_terms')) for r in answerable),
               'unanswerable_questions': len(negative),
               'unanswerable_abstentions': sum(r.get('response', {}).get('status') == 'insufficient_context' for r in negative),
               'source_leakage': sum(bool(r.get('source_leakage')) for r in results),
               'note': 'Term matching is diagnostic; not proof of answer correctness. Ground truth pages use physical PDF numbering.'}
    (OUTPUT / f'{args.label}_{args.mode}_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
