"""Question-independent visual descriptions aid retrieval; pixels remain evidence."""
import json
import re
from pathlib import Path

from backend.settings import DATA_DIR
from backend.schemas import SearchResult


def _cover_results(query,source,limit,side):
    """An explicit cover request is a page constraint, not a caption guess."""
    from backend.ingestion import list_document_statuses
    path=DATA_DIR/'visual_index.json'
    hints=json.loads(path.read_text(encoding='utf-8')) if path.is_file() else []
    query_terms=set(re.findall(r'\w{3,}',query.casefold()))
    candidates=[]
    root=(DATA_DIR/'pdf_assets/v2').resolve()
    for document in list_document_statuses():
        if document['status']!='complete' or source and document['filename']!=source:continue
        summary=document.get('extraction_summary') or {}
        count=summary.get('page_count')
        if type(count) is not int or count<1:continue
        manifest_path=Path(summary.get('manifest_path','')).resolve()
        if not manifest_path.is_relative_to(root) or not manifest_path.is_file():continue
        number=1 if side=='front' else count
        page_path=manifest_path.parent/f'page-{number}.json'
        if not page_path.is_file():continue
        page=json.loads(page_path.read_text(encoding='utf-8'))
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        title={t for t in re.findall(r'\w{3,}',document['filename'].casefold())
               if t.isalpha() and t not in ('pdf','class','book','the')}
        title_score=len(title & query_terms)/max(1,len(title))
        hint=' '.join(r.get('description','')for r in hints if
            r['metadata'].get('document_id')==document['document_id'] and r['metadata'].get('page')==number)
        content_score=len(query_terms & set(re.findall(r'\w{3,}',hint.casefold())))
        meta=dict(document_id=document['document_id'],document_sha256=manifest['document_sha256'],
            page=number,source=document['filename'],chunk=f'visual-page-{number}',content_type='visual_page',
            page_asset=page['page_asset'],evidence_path=str(page_path),pdf_summary=json.dumps(summary),
            extraction_version=2,potential_math_layout=page.get('potential_math_layout',False),
            visual_retrieval='explicit_'+side+'_cover_page')
        value=SearchResult(text=page['normalized_native_text'] or 'Inspect the original cover image.',
            source=document['filename'],page=number,score=1,metadata=meta)
        candidates.append((title_score,content_score,value))
    if not candidates:return []
    best=max(c[0]for c in candidates)
    if not source:
        if best==0 and len(candidates)>1:return []
        candidates=[c for c in candidates if c[0]==best]
    candidates.sort(key=lambda item:(-item[1],item[2].source))
    return [c[2]for c in candidates[:limit]]


def enrich_results(query,results,source,limit):
    from backend.local_inference import visual_question,cover_request
    side=cover_request(query)
    if side:return _cover_results(query,source,limit,side)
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
