"""Live API edge cases in the isolated runtime; only synthetic docs are deleted."""
import io
import json
import time
from pathlib import Path
import httpx
import pymupdf
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase5'

def fixtures():
    result=[('corrupt.pdf',b'%PDF-1.7\nnot a document','failed'),('empty.pdf',b'','failed')]
    with pymupdf.open() as pdf:
        pdf.new_page()
        result.append(('blank.pdf',pdf.tobytes(),'failed'))
        result.append(('encrypted.pdf',pdf.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw='synthetic-owner',user_pw='synthetic-password'),'failed'))
    image=Image.new('RGB',(1000,400),'white')
    draw=ImageDraw.Draw(image)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',42)
    draw.text((40,120),'Archive code is CEDAR-42.',font=font,fill='black')
    stream=io.BytesIO();image.save(stream,format='PNG')
    with pymupdf.open() as pdf:
        page=pdf.new_page(width=600,height=240)
        page.insert_image(page.rect,stream=stream.getvalue())
        result.append(('scanned-control.pdf',pdf.tobytes(),'complete'))
    return result

def main():
    checks=[]
    def save():
        (OUT/'lifecycle.json').write_text(json.dumps(checks,indent=2,ensure_ascii=False),encoding='utf8')
    with httpx.Client(base_url='http://127.0.0.1:9831',timeout=240,trust_env=False) as client:
        originals=client.get('/v1/documents').json()['documents']
        assert len(originals)==5 and all(d['status']=='complete'for d in originals)
        original=originals[0]
        from evals.pdf_phase5.ingest import SOURCES
        payload=(SOURCES/original['filename']).read_bytes()
        response=client.post('/v1/ingest',files={'file':('renamed-copy.pdf',payload,'application/pdf')})
        checks.append(dict(check='duplicate_completed',passed=response.status_code==409,response=response.json()));save()
        response=client.post('/v1/ingest',files={'file':('bad.exe',b'bad','application/octet-stream')})
        checks.append(dict(check='invalid_extension',passed=response.status_code==400,response=response.json()));save()
        response=client.post('/v1/ingest',files={'file':('oversized.pdf',b'x'*(26*1024*1024),'application/pdf')})
        checks.append(dict(check='oversized',passed=response.status_code==413,response=response.json()));save()
        response=client.post('/upload',files={'file':('oversized-legacy.pdf',b'x'*(26*1024*1024),'application/pdf')})
        checks.append(dict(check='oversized_legacy',passed=response.status_code==413,response=response.json()));save()
        for name,payload,expected in fixtures():
            response=client.post('/v1/ingest',files={'file':(name,payload,'application/pdf')})
            response.raise_for_status();identifier=response.json()['document_id'];progress=[]
            if expected=='complete':
                busy=client.delete('/v1/documents/'+identifier)
                checks.append(dict(check='busy_delete',passed=busy.status_code==409,response=busy.json()));save()
                duplicate=client.post('/v1/ingest',files={'file':(name,payload,'application/pdf')})
                checks.append(dict(check='duplicate_active',passed=duplicate.status_code==409,response=duplicate.json()));save()
            start=time.monotonic()
            while time.monotonic()-start<600:
                doc=client.get('/v1/documents/'+identifier).json()['document']
                if not progress or progress[-1]!=doc['status']:progress.append(doc['status'])
                if doc['status'] in ('complete','failed'):break
                time.sleep(3)
            checks.append(dict(check=name,passed=doc['status']==expected,document=doc,progress=progress));save()
            if expected=='complete':
                evidence=client.get(f'/v1/documents/{identifier}/evidence/1').json()
                response=client.post('/v1/ask',json=dict(question='What is the archive code?',source=name,retrieval_mode='hybrid'))
                value=response.json()
                checks.append(dict(check='scanned_pdf_answer',passed=response.status_code==200 and value.get('status')=='answered' and 'CEDAR-42' in value.get('answer',''),response=value,evidence=evidence));save()
            response=client.delete('/v1/documents/'+identifier)
            response.raise_for_status()
            missing=client.get('/v1/documents/'+identifier).status_code
            evidence_code=client.get(f'/v1/documents/{identifier}/evidence/1').status_code
            checks.append(dict(check=name+'_delete',passed=missing==404 and evidence_code==404,response=response.json()));save()
        documents=client.get('/v1/documents').json()['documents']
        assert {d['document_id']for d in documents}=={d['document_id']for d in originals}
    print('Live lifecycle checks:',sum(c['passed']for c in checks),'/',len(checks),flush=True)
    assert all(c['passed']for c in checks)

if __name__=='__main__':
    import sys
    sys.path.insert(0,str(ROOT))
    main()
