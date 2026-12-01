"""Verify real extracted assets, frozen evidence and index provenance locally."""
import hashlib
import json
import sys
import time
from pathlib import Path

import httpx
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'data/local_debug/phase2'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def audit():
    records = read(OUT/'ingestion.json')
    failures,metrics,assets = [],[],set()
    # Verify the seal without enforcing Phase One's intentionally obsolete
    # invariant that production code must remain unchanged forever.
    seal = read(ROOT/'data/local_debug/phase1/results_seal.json')
    for relative,digest in seal['sha256'].items():
        assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==digest,relative
    manifests = {}
    originals = {r['filename']:r['sha256'] for r in read(ROOT/'data/local_debug/phase1/corpus_manifest.json')}
    snapshot = read(OUT/'server_source_snapshot.json')
    assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest for name,digest in snapshot.items())
    for record in records:
        doc = record['document']
        assert doc['status']=='complete',record['filename']
        manifest = read(doc['extraction_summary']['manifest_path'])
        manifests[record['filename']] = manifest
        assert manifest['schema_version']==2
        original = Path(r'C:\Users\hp\OneDrive\Desktop\MiTaWa')/record['filename']
        assert hashlib.sha256(original.read_bytes()).hexdigest()==manifest['document_sha256']
        assert manifest['document_sha256']==originals[record['filename']]
        counts = dict(pages=len(manifest['pages']),tables=0,regions=0,ocr_regions=0,ocr_failed=0,
                      ocr_skipped=0,accepted_lines=0,duplicate_lines=0,low_confidence_lines=0,
                      unknown_glyph_pages=0,table_blank_cells=0,merged_cells=0,warnings=0)
        for page in manifest['pages']:
            assert page['math_normalization_scope']=='confirmed_table_cells_only'
            assert isinstance(page['potential_math_layout'],bool)
            assert read(page['evidence_path'])==page
            assets.add(page['page_asset'])
            counts['unknown_glyph_pages'] += bool(page['unknown_glyphs'])
            counts['warnings'] += len(page['warnings'])
            for region in page['regions']:
                counts['regions'] += 1
                assets.add(region['asset'])
                x0,y0,x1,y1 = region['bbox']
                assert 0<=x0<x1<=page['width']+.01 and 0<=y0<y1<=page['height']+.01
                status = region['ocr_status']
                assert status in ('complete','failed','skipped')
                counts[{'complete':'ocr_regions','failed':'ocr_failed','skipped':'ocr_skipped'}[status]] += 1
                if status in ('failed','skipped'):
                    assert region['reason']
                for line in region['ocr_lines']:
                    lx0,ly0,lx1,ly1=line['bbox']
                    assert 0<=lx0<lx1<=page['width']+.01 and 0<=ly0<ly1<=page['height']+.01
                    counts[{'accepted':'accepted_lines','duplicate_native':'duplicate_lines',
                            'low_confidence':'low_confidence_lines'}[line['status']]] += 1
            for table in page['tables']:
                counts['tables'] += 1
                assets.add(table['asset'])
                for row in table['rows']:
                    for cell in row:
                        if cell['bbox']:
                            cx0,cy0,cx1,cy1=cell['bbox']
                            assert 0<=cx0<cx1<=page['width']+.01 and 0<=cy0<cy1<=page['height']+.01
                        if cell['state']=='blank':
                            assert not cell['text'].strip()
                            counts['table_blank_cells'] += 1
                        if cell['state']=='merged':
                            assert cell['merged_owner'] is not None
                            counts['merged_cells'] += 1
        metrics.append(dict(filename=record['filename'],**counts))
    for asset in sorted(assets):
        with Image.open(asset) as image:
            image.verify()
    assert sum(d['pages'] for d in metrics)==188
    names = list(manifests)
    for name,page_number in ((names[2],2),(names[3],54)):
        page = manifests[name]['pages'][page_number-1]
        table = next(t for t in page['tables'] if 'Base' in t['headers'] and 'Index' in t['headers'])
        assert table['rows'][1][2]['text']=='3'
        assert table['rows'][1][3]['text']=='4'
        assert table['rows'][4][5]['text']=='81/2401'
        assert table['rows'][4][4]['text']=='3/7×3/7×3/7×3/7'
        assert all(table['rows'][4][i]['state']=='blank' for i in (1,2,3))
        assert table['rows'][1][1]['text']=='3^(4)'
        assert 'thetableb/Indices' not in page['normalized_native_text']
        assert '(1.Complete)/(Sr.No.)' not in page['normalized_native_text']
    for name,page_number in ((names[2],9),(names[3],61)):
        text=manifests[name]['pages'][page_number-1]['normalized_native_text']
        assert '2011201220132014/0' not in text and '0/(X-axis)' not in text
    factorization=manifests[names[3]]['pages'][30]
    assert '15 = 3/3' not in factorization['normalized_native_text']
    assert factorization['potential_math_layout']
    with httpx.Client(base_url='http://127.0.0.1:9828',timeout=120) as client:
        api = []
        for record in records:
            manifest = manifests[record['filename']]
            number = 2 if record['filename']==names[2] else (61 if record['filename']==names[3] else 1)
            url = f"/v1/documents/{record['document_id']}/evidence/{number}"
            response = client.get(url)
            response.raise_for_status()
            entry = response.json()
            candidates = [entry['page_asset']]+[r['asset'] for r in entry['regions'][:2]]+[t['asset'] for t in entry['tables'][:1]]
            if entry['regions']:
                candidates.append(max(entry['regions'],key=lambda r:(r['bbox'][2]-r['bbox'][0])*(r['bbox'][3]-r['bbox'][1]))['asset'])
            for asset in dict.fromkeys(candidates):
                result = client.get(url+'/assets/'+Path(asset).name)
                result.raise_for_status()
                assert result.content.startswith(b'\x89PNG')
                api.append(dict(document=record['filename'],page=number,asset=Path(asset).name,status=200))
            time.sleep(.7)
        ready = client.get('/readyz').json()
        assert ready['status']=='ready'
    results = dict(documents=metrics,asset_files_verified=len(assets),api_checks=api,readiness=ready,
                   targeted_table_assertions='passed',phase1_seal_verified=True,failures=failures)
    (OUT/'extraction_audit.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    audit()
