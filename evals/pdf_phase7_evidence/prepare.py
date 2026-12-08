"""Reingest unchanged private PDFs into new indexes; preserve prior evidence."""
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

from evals.pdf_phase7_evidence.config import ROOT,OUT,RUNTIME,configure


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    previous=ROOT/'data/local_debug/phase5/runtime_final'
    assert not RUNTIME.exists(),'Never overwrite a Phase Seven runtime'
    OUT.mkdir(parents=True,exist_ok=True)
    historical={str(p.relative_to(ROOT)):sha(p) for base in (
        ROOT/'data/local_debug/phase5',ROOT/'data/local_debug/phase6_accuracy')
        for p in base.rglob('*') if p.is_file() and p.suffix in ('.json','.pdf','.png')}
    (OUT/'historical_seal.json').write_text(json.dumps(historical,indent=2))
    configure()
    # Reuse OCR inference cache, never old normalized text or indexed rows.
    cache=previous/'pdf_assets/v2/ocr_cache'
    if cache.exists():shutil.copytree(cache,RUNTIME/'pdf_assets/v2/ocr_cache')
    os.environ['LOCAL_INFERENCE_ENABLED']='false'
    from backend.ingestion import register_document,_update
    from backend.ingestion_v2 import ingest_document_v2
    old=json.loads((previous/'document_registry.json').read_text(encoding='utf8'))
    records=[]
    for identifier,record in old.items():
        path=RUNTIME/'uploads'/Path(record['stored_path']).name
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(record['stored_path'],path)
        assert sha(path)==record['content_hash']
        register_document(identifier,record['filename'],path,record['content_hash'])
        start=time.monotonic()
        result=ingest_document_v2(identifier,path,record['filename'])
        records.append(dict(document_id=identifier,filename=record['filename'],sha256=sha(path),
            seconds=round(time.monotonic()-start,3),result=result))
        (OUT/'ingestion.json').write_text(json.dumps(records,indent=2))
        print(record['filename'],result,flush=True)
        assert result['status']=='complete'
    # Reuse original question-independent hints only after verifying identical
    # page image bytes. They remain retrieval hints, never answer evidence.
    hints=json.loads((previous/'visual_index.json').read_text(encoding='utf8'))
    for hint in hints:
        meta=hint['metadata']
        old_asset=Path(meta['page_asset'])
        new_asset=Path(str(old_asset).replace(str(previous),str(RUNTIME)))
        assert sha(old_asset)==sha(new_asset)==hint['image_sha256']
    rewritten=json.dumps(hints,ensure_ascii=False).replace(
        str(previous).replace('\\','\\\\'),str(RUNTIME).replace('\\','\\\\'))
    (RUNTIME/'visual_index.json').write_text(rewritten,encoding='utf8')
    (OUT/'hint_reuse.json').write_text(json.dumps(dict(count=len(hints),
        method='Question-independent descriptions reused after identical full-page PNG SHA256 checks; all source text, rows and indexes regenerated.'),indent=2))
    for name,digest in historical.items():assert sha(ROOT/name)==digest,name
    print('Historical evidence unchanged; reused hints:',len(hints),flush=True)


if __name__=='__main__':
    main()
