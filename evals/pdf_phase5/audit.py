"""Audit observable response provenance; never scores semantic accuracy."""
import argparse,hashlib,json,re,unicodedata
from collections import Counter
from pathlib import Path
import httpx
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase5'

def normalized(text):
    return ' '.join(unicodedata.normalize('NFC',text).split())

def main(label, split='development'):
    if not re.fullmatch(r'[a-z0-9_-]+',label):raise ValueError('Invalid run label')
    directory=OUT/label
    freeze=json.loads((ROOT/'evals/pdf_phase1/freeze.json').read_text())
    dataset=ROOT/'evals/pdf_phase1'/f'{split}.json'
    assert hashlib.sha256(dataset.read_bytes()).hexdigest()==freeze[split+'_sha256']
    cases={c['id']:c for c in json.loads(dataset.read_text(encoding='utf-8'))}
    assert len(cases)==(60 if split=='development' else 40) and all(c['split']==split for c in cases.values())
    summary={'semantic_acceptance':'Requires separate manual source review; this audit proves provenance only.',
             'dataset_sha256':freeze[split+'_sha256'],'scopes':{}}
    cache={}
    with httpx.Client(base_url='http://127.0.0.1:9831',trust_env=False,timeout=30) as client:
        for scope in ('filtered','combined'):
            path=directory/f'{scope}.json'
            if not path.exists():continue
            rows=json.loads(path.read_text(encoding='utf-8'));errors=[];quotes=images=0
            for row in rows:
                identifier=row['case_id'];value=row['response'];chunks=value.get('retrieved_chunks',[])
                def error(reason):errors.append(dict(case_id=identifier,reason=reason))
                if row['http_status']!=200:error('HTTP failure')
                if value.get('confidence') is not None or value.get('grounding_metrics') is not None:error('Unexpected confidence score')
                expected_source=row['request'].get('source')
                if expected_source and any(c['source']!=expected_source for c in chunks):error('Source-filter leakage')
                claims=value.get('inference',{}).get('grounding',{}).get('claims',[])
                if value['status']=='answered' and not claims:error('Answered without checked claims')
                for claim in claims:
                    for proof in claim['evidence']:
                        index=proof['context_index']
                        if not 1<=index<=len(chunks):error('Unavailable proof index');continue
                        chunk=chunks[index-1]
                        if proof['source']!=chunk['source'] or proof['page']!=chunk['page']:error('Incorrect proof provenance')
                        quote=proof.get('quote')
                        if quote:
                            quotes+=1
                            text=normalized(chunk['text'])
                            if normalized(quote) not in text:error('Source quote mismatch')
                            span=proof.get('normalized_span')
                            if span and text[span[0]:span[1]]!=quote:error('Incorrect source span')
                        if proof.get('image_sha256'):
                            images+=1;url=proof.get('url','')
                            if not re.fullmatch(r'/v1/documents/[a-z0-9]+/evidence/\d+/assets/[A-Za-z0-9_.-]+',url):error('Unexpected image route');continue
                            if url not in cache:
                                response=client.get(url)
                                cache[url]=(response.status_code,hashlib.sha256(response.content).hexdigest())
                            if cache[url]!=(200,proof['image_sha256']):error('Image bytes differ from model evidence')
                for citation in value.get('citations',[]):
                    if not any(c['chunk_id']==citation['chunk_id'] and c['source']==citation['source'] for c in chunks):error('Citation outside retrieved contexts')
            refusals=[r['case_id'] for r in rows if cases[r['case_id']]['answerable'] and r['response']['status']!='answered']
            latencies=sorted(r['latency_seconds'] for r in rows)
            summary['scopes'][scope]=dict(count=len(rows),complete=len(rows)==len(cases),
                statuses=dict(Counter(r['response']['status'] for r in rows)),
                answerable_refusals=refusals,provenance_errors=errors,quote_checks=quotes,image_checks=images,
                median_seconds=latencies[len(latencies)//2] if latencies else None,
                response_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (directory/'provenance_audit.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--label',required=True)
    parser.add_argument('--split',choices=['development','held_out'],default='development');args=parser.parse_args();main(args.label,args.split)
