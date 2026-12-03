"""Audit actual source/image bindings and latency; never substitutes for content review."""
import argparse
import hashlib
import json
import math
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path
import httpx

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase6_accuracy'

def norm(text):return ' '.join(unicodedata.normalize('NFC',text).split())

def main(directory,kind):
    directory=(OUT/directory).resolve();assert directory.is_relative_to(OUT.resolve())
    target=directory/'provenance_audit.json';assert not target.exists(),'Preserve previous audit'
    if kind=='prospective':
        cases=json.loads((directory/'cases.json').read_text(encoding='utf8'))['cases']
    else:
        name='held_out' if kind=='known_questions' else 'development'
        cases=json.loads((ROOT/f'evals/pdf_phase1/{name}.json').read_text(encoding='utf8'))
    ids={c['id']for c in cases};summary=dict(semantic_acceptance='Requires separate source-based content review.',scopes={})
    cache={}
    with httpx.Client(base_url='http://127.0.0.1:9831',trust_env=False,timeout=30) as client:
        for scope in ('filtered','combined'):
            path=directory/f'{scope}.json';rows=json.loads(path.read_text(encoding='utf8'))
            assert len(rows)==len(cases) and {r['case_id']for r in rows}==ids
            errors=[];quotes=images=0
            for row in rows:
                value=row['response'];chunks=value.get('retrieved_chunks',[])
                claims=value.get('inference',{}).get('grounding',{}).get('claims',[])
                def error(text):errors.append(dict(case_id=row['case_id'],error=text))
                if value['status']=='answered' and not claims:error('Answered without checked claims')
                for claim in claims:
                    for proof in claim['evidence']:
                        index=proof['context_index']
                        if not 1<=index<=len(chunks):error('Unavailable proof index');continue
                        chunk=chunks[index-1]
                        if proof['source']!=chunk['source'] or proof['page']!=chunk['page']:error('Incorrect proof provenance')
                        quote=proof.get('quote')
                        if quote:
                            quotes+=1;text=norm(chunk['text'])
                            if norm(quote) not in text:error('Quote not in original context')
                            span=proof.get('normalized_span')
                            if span and text[span[0]:span[1]]!=quote:error('Incorrect quote span')
                        if proof.get('image_sha256'):
                            images+=1;url=proof.get('url','')
                            if not re.fullmatch(r'/v1/documents/[a-z0-9]+/evidence/\d+/assets/[A-Za-z0-9_.-]+',url):error('Unexpected image URL');continue
                            if url not in cache:
                                response=client.get(url);cache[url]=(response.status_code,hashlib.sha256(response.content).hexdigest())
                            if cache[url]!=(200,proof['image_sha256']):error('Original image bytes differ')
                    if claim.get('attestation')=='source_excerpt' and not any(norm(claim['text']) in norm(p.get('quote','')) for p in claim['evidence']):
                        error('Source excerpt is not bound to its own quote')
            values=sorted(r['latency_seconds']for r in rows)
            summary['scopes'][scope]=dict(count=len(rows),statuses=dict(Counter(r['response']['status']for r in rows)),
                provenance_errors=errors,quote_checks=quotes,image_checks=images,
                median_seconds=round(statistics.median(values),3),p95_seconds=values[math.ceil(.95*len(values))-1],
                response_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    target.write_text(json.dumps(summary,indent=2),encoding='utf8');print(json.dumps(summary,indent=2))
    assert not any(s['provenance_errors']for s in summary['scopes'].values())

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--directory',required=True)
    parser.add_argument('--kind',choices=['development','known_questions','prospective'],required=True)
    args=parser.parse_args();main(args.directory,args.kind)
