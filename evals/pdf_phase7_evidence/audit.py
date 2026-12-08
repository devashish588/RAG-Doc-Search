"""Source-span, filter and image-byte audit; content grading is separate."""
import argparse
import hashlib
import json
import math
import statistics
from collections import Counter

import httpx

from backend.local_grounding import normalize
from evals.pdf_phase7_evidence.config import OUT,PORT


def audit(label,split):
    directory=OUT/label if split=='prospective' else OUT/label/split
    target=directory/'provenance_audit.json'
    assert not target.exists(),'Never overwrite a prior audit'
    summary=dict(semantic_acceptance='Requires separate original-source content review.',scopes={})
    cache={}
    with httpx.Client(base_url=f'http://127.0.0.1:{PORT}',trust_env=False,timeout=30) as client:
        for scope in ('filtered','combined'):
            rows=json.loads((directory/f'{scope}.json').read_text(encoding='utf8'))
            errors=[];quotes=images=operands=0
            for row in rows:
                value=row['response'];chunks=value.get('retrieved_chunks',[])
                claims=value.get('inference',{}).get('grounding',{}).get('claims',[])
                def error(message):errors.append(dict(case_id=row['case_id'],error=message))
                if scope=='filtered' and any(c['source']!=row['request']['source'] for c in chunks):error('Source filter leakage')
                if value.get('status')=='answered' and not claims:error('Answered without checked claims')
                for claim in claims:
                    for proof in claim['evidence']:
                        index=proof['context_index']
                        if type(index) is not int or not 1<=index<=len(chunks):error('Unavailable proof index');continue
                        chunk=chunks[index-1]
                        if proof['source']!=chunk['source'] or proof['page']!=chunk['page']:error('Incorrect proof provenance')
                        quote=proof.get('quote')
                        if quote:
                            quotes+=1;text=normalize(chunk['text'])
                            if normalize(quote) not in text:error('Quote absent from original context')
                            span=proof.get('normalized_span')
                            if span and text[span[0]:span[1]]!=quote:error('Incorrect quote span')
                        if proof.get('image_sha256'):
                            images+=1;url=proof.get('url','')
                            if url not in cache:
                                response=client.get(url)
                                cache[url]=(response.status_code,hashlib.sha256(response.content).hexdigest())
                            if cache[url]!=(200,proof['image_sha256']):error('Original image bytes differ')
                    if claim.get('attestation')=='source_excerpt' and not any(
                        normalize(claim['text']) in normalize(p.get('quote','')) for p in claim['evidence']):
                        error('Source excerpt is not bound to its own quotation')
                for binding in value.get('inference',{}).get('calculation',{}).get('operand_bindings',[]):
                    operands+=1;index=binding['context_index'];a,b=binding['span']
                    if not 1<=index<=len(chunks) or chunks[index-1]['text'][a:b]!=binding['literal']:
                        error('Numeric operand span differs from source')
                    from backend.local_inference import source_numbers
                    from fractions import Fraction
                    for a,b in binding.get('occurrences',[]):
                        if source_numbers(chunks[index-1]['text'][a:b])!={Fraction(binding['value'])}:
                            error('Repeated operand occurrence differs from source')
            durations=sorted(r['latency_seconds']for r in rows)
            summary['scopes'][scope]=dict(count=len(rows),statuses=dict(Counter(r['response'].get('status')for r in rows)),
                quote_checks=quotes,image_checks=images,operand_checks=operands,provenance_errors=errors,
                median_seconds=statistics.median(durations),p95_seconds=durations[math.ceil(.95*len(durations))-1])
    target.write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
    assert not any(s['provenance_errors']for s in summary['scopes'].values())


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--label',required=True)
    parser.add_argument('--split',choices=['development','known_questions','prospective'],required=True)
    args=parser.parse_args()
    import re
    assert re.fullmatch('[a-z0-9_-]+',args.label)
    audit(args.label,args.split)
