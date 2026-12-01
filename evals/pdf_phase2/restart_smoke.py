"""Compare five development requests before/after a controlled local restart."""
import argparse
import json
from pathlib import Path

import httpx

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase2'


def main(stage):
    cases=json.loads((ROOT/'evals/pdf_phase1/development.json').read_text(encoding='utf-8'))
    names=['7th class General Science Mini Book.pdf','7th class Mathematics Mini Book.pdf',
           '7th class Mathematics Performace Checker.pdf','7th class Mathematics.pdf','worst cases, 7th science.pdf']
    rows=[]
    with httpx.Client(base_url='http://127.0.0.1:9828',timeout=120) as client:
        assert client.get('/health').json()['answer_model'] is None
        for identifier in ['s01','m03','i06','b07','w03']:
            case=next(c for c in cases if c['id']==identifier)
            response=client.post('/v1/ask',json=dict(question=case['question'],source=names[case['scope_document']-1],
                retrieval_mode='hybrid',top_k_dense=5,top_k_sparse=5,top_k_fused=5,top_k_final=5))
            response.raise_for_status()
            data=response.json()
            assert data['retrieved_chunks']
            for chunk in data['retrieved_chunks']:
                meta=chunk['metadata']
                assert meta['extraction_version']==2 and meta['document_sha256']
                assert Path(meta['evidence_path']).is_file()
            rows.append(dict(case_id=identifier,response=data))
        ready=client.get('/readyz').json()
        assert ready['status']=='ready'
        documents=client.get('/v1/documents').json()['documents']
        assert len(documents)==5 and all(d['status']=='complete' for d in documents)
        for doc in documents:
            result=client.get(f"/v1/documents/{doc['document_id']}/evidence/1")
            result.raise_for_status()
            asset=Path(result.json()['page_asset']).name
            image=client.get(f"/v1/documents/{doc['document_id']}/evidence/1/assets/{asset}")
            assert image.status_code==200 and image.content.startswith(b'\x89PNG')
    result=dict(stage=stage,development_requests=5,held_out_requests=0,records=rows,readiness=ready)
    if stage=='after':
        before=json.loads((OUT/'restart_before.json').read_text(encoding='utf-8'))
        result['unchanged_chunk_id_orders']=[a['case_id'] for a,b in zip(before['records'],rows)
            if [c['chunk_id'] for c in a['response']['retrieved_chunks']]==[c['chunk_id'] for c in b['response']['retrieved_chunks']]]
        result['unchanged_answer_bodies']=[a['case_id'] for a,b in zip(before['records'],rows)
            if a['response']['answer']==b['response']['answer']]
    (OUT/f'restart_{stage}.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(stage,'5 requests, 5 persisted document records and 5 evidence PNGs passed',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['before','after'])
    main(parser.parse_args().stage)
