"""Question-independent visual descriptions aid retrieval; pixels remain evidence."""
import json
import re
from pathlib import Path

from backend.settings import DATA_DIR
from backend.schemas import SearchResult


def enrich_results(query,results,source,limit):
    from backend.local_inference import visual_question
    path=DATA_DIR/'visual_index.json'
    if not visual_question(query) or not path.is_file():return results
    records=json.loads(path.read_text(encoding='utf-8'))
    from backend.ingestion import get_document_status
    records=[r for r in records if (not source or r['source']==source) and
             (get_document_status(r['metadata'].get('document_id','')) or {}).get('status')=='complete']
    terms=set(re.findall(r'\b\w{3,}\b',query.lower()))-{'the','what','which','shown','this','that','according'}
    if not terms:return results
    figure=re.search(r'\bfig(?:ure)?\.?\s*(\d+(?:\.\d+)+)',query,re.I)
    ranked=[]
    for record in records:
        words=set(re.findall(r'\b\w{3,}\b',record.get('description','').lower()))
        score=len(terms & words)/len(terms)
        if figure:
            label=re.escape(figure[1])
            evidence=record.get('native_text','')+'\n'+record.get('description','')
            caption=re.search(r'\bfig(?:ure)?\.?\s*'+label+r'(?![\d.])',evidence,re.I) or re.search(r'(?:^|\n)\s*'+label+r'\s+(?=[A-Z][A-Za-z]{2,})',evidence)
            if caption:score+=2
        if score>0:ranked.append((score,record))
    ranked.sort(key=lambda pair:pair[0],reverse=True)
    enriched=[]
    seen_images=set()
    def identity(result):
        return (result.metadata.get('document_sha256'),result.page,result.text)
    identities=set()
    for score,record in ranked[:2]:
        if record['image_sha256'] in seen_images:continue
        seen_images.add(record['image_sha256'])
        matches=[r for r in results if r.metadata.get('document_sha256')==record['metadata'].get('document_sha256') and r.page==record['metadata']['page']]
        if matches:
            # Promote actual retrieved chunks without replacing rows with page prose.
            selected=matches[0]
        else:
            meta=dict(record['metadata'],visual_retrieval='generated_description_hint',
                      visual_description=record['description'])
            selected=SearchResult(text=record['native_text'] or 'Inspect the source page image.',
                source=record['source'],page=meta['page'],score=min(score,1.0),metadata=meta)
        key=identity(selected)
        if key not in identities:
            enriched.append(selected)
            identities.add(key)
    for result in results:
        key=identity(result)
        if key not in identities:
            enriched.append(result)
            identities.add(key)
    return enriched[:limit]
