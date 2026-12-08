"""Fresh ingestion of the four retained PDFs; never opens the excluded PDF."""
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

from evals.pdf_phase8_four_pdf.config import ROOT,OUT,RUNTIME,configure,scope


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def retained_ocr_keys(runtime, records):
    """Select cache keys from OCR regions of the retained documents only."""
    keys=set()
    for record in records:
        asset_dir=runtime/'pdf_assets/v2'/record['content_hash']
        for evidence in asset_dir.glob('page-*.json'):
            page=json.loads(evidence.read_text(encoding='utf8'))
            for region in page['regions']:
                if region.get('ocr_status')=='complete':
                    asset=Path(region['asset'])
                    assert asset.resolve().is_relative_to(asset_dir.resolve())
                    keys.add(sha(asset)+'.json')
    return keys


def main():
    assert not RUNTIME.exists(),'Never overwrite a Phase Eight runtime'
    previous=ROOT/'data/local_debug/phase7_evidence/runtime'
    selection=scope();excluded=selection['excluded']['document_id']
    old=json.loads((previous/'document_registry.json').read_text(encoding='utf8'))
    retained={r['document_id']for r in selection['included']}
    assert excluded not in retained and len(retained)==4
    configure()
    # OCR results are source-derived. Copy only keys for original retained
    # document regions; never import unrelated historical cache entries.
    cache=previous/'pdf_assets/v2/ocr_cache'
    target=RUNTIME/'pdf_assets/v2/ocr_cache';target.mkdir(parents=True)
    for key in retained_ocr_keys(previous,[old[i]for i in retained]):
        if (cache/key).is_file():shutil.copy2(cache/key,target/key)
    os.environ['LOCAL_INFERENCE_ENABLED']='false'
    from backend.ingestion import register_document,_update,get_document_status
    from backend.ingestion_v2 import ingest_document_v2
    records=[]
    for identifier in [r['document_id']for r in selection['included']]:
        record=old[identifier]
        assert identifier!=excluded
        path=RUNTIME/'uploads'/Path(record['stored_path']).name
        path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(record['stored_path'],path)
        assert sha(path)==record['content_hash']
        register_document(identifier,record['filename'],path,record['content_hash'])
        start=time.monotonic();result=ingest_document_v2(identifier,path,record['filename'])
        records.append(dict(document_id=identifier,filename=record['filename'],sha256=sha(path),
            seconds=round(time.monotonic()-start,3),result=result))
        (OUT/'ingestion.json').write_text(json.dumps(records,indent=2))
        print(record['filename'],result,flush=True);assert result['status']=='complete'
    hints=[r for r in json.loads((previous/'visual_index.json').read_text(encoding='utf8'))
           if r['metadata']['document_id']in retained]
    def rebase(value):
        if isinstance(value,str):return value.replace(str(previous),str(RUNTIME))
        if isinstance(value,list):return [rebase(v)for v in value]
        if isinstance(value,dict):return {k:rebase(v)for k,v in value.items()}
        return value
    updated=[]
    for hint in hints:
        image=Path(hint['metadata']['page_asset']);new=Path(str(image).replace(str(previous),str(RUNTIME)))
        assert sha(image)==sha(new)==hint['image_sha256']
        hint=rebase(hint)
        page=json.loads(Path(hint['metadata']['evidence_path']).read_text(encoding='utf8'))
        hint['native_text']=page['normalized_native_text']
        summary=get_document_status(hint['metadata']['document_id'])['extraction_summary']
        hint['metadata']['pdf_summary']=json.dumps(summary)
        updated.append(hint)
    (RUNTIME/'visual_index.json').write_text(json.dumps(updated,indent=2,ensure_ascii=False),encoding='utf8')
    for identifier in retained:
        record=get_document_status(identifier);summary=record['extraction_summary']
        count=sum(r['metadata']['document_id']==identifier for r in updated)
        summary['visual_hints']=dict(status='reused_verified_page_images',pages=count)
        _update(identifier,extraction_summary=summary)
    verify_scope()


def verify_scope():
    from backend.vector_store import get_vector_store
    from backend.bm25_index import get_bm25_index
    selection=scope();allowed={r['document_id']for r in selection['included']}
    registry=json.loads((RUNTIME/'document_registry.json').read_text(encoding='utf8'))
    assert set(registry)==allowed
    data=get_vector_store().get(include=['metadatas'])
    vector_ids={m['document_id']for m in data['metadatas']}
    sparse=get_bm25_index();sparse_ids={m['document_id']for m in sparse._chunk_metadatas}
    assert vector_ids==sparse_ids==allowed
    hints=json.loads((RUNTIME/'visual_index.json').read_text(encoding='utf8'))
    assert {h['metadata']['document_id']for h in hints}<=allowed
    cache=RUNTIME/'pdf_assets/v2/ocr_cache'
    assert {p.name for p in cache.glob('*.json')}<=retained_ocr_keys(RUNTIME,registry.values())
    assert len(list((RUNTIME/'uploads').glob('*.pdf')))==4
    pages=sum(r['extraction_summary']['page_count']for r in registry.values());assert pages==72
    record=dict(passed=True,excluded=selection['excluded'],included_documents=4,pages=pages,
        vector_chunks=len(data['metadatas']),sparse_chunks=len(sparse._chunk_metadatas),hints=len(hints))
    (OUT/'scope_verification.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)


if __name__=='__main__':main()
