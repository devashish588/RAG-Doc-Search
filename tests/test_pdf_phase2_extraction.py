"""Geometry, coverage, recovery and evidence-contract regressions for Phase Two."""
import hashlib
import json
from io import BytesIO
from types import SimpleNamespace

import pymupdf
import pytest
from langchain_core.documents import Document
from PIL import Image,ImageDraw,ImageFont

from backend import pdf_extraction as extraction
from backend.pdf_layout import PageLayout
from backend.chunking import get_chunker


@pytest.fixture(autouse=True)
def assets(tmp_path,monkeypatch):
    monkeypatch.setattr(extraction,'DATA_DIR',tmp_path/'data')


def write_pdf(tmp_path,draw):
    path = tmp_path/'input.pdf'
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600,height=500)
        draw(page)
        pdf.save(path)
    return path


def evidence(docs):
    return json.loads(open(docs[0].metadata['evidence_path'],encoding='utf-8').read())


@pytest.mark.parametrize('top,bottom', [('81','2401'),('5','8'),('x+1','y-2'),('-3','7')])
def test_fraction_requires_real_bar_and_preserves_math(tmp_path,top,bottom):
    def draw(p):
        width = max(pymupdf.get_text_length(top,fontsize=12),pymupdf.get_text_length(bottom,fontsize=12))
        p.insert_text((100+(width-pymupdf.get_text_length(top,fontsize=12))/2,100),top,fontsize=12)
        p.draw_line((99,105),(101+width,105))
        p.insert_text((100+(width-pymupdf.get_text_length(bottom,fontsize=12))/2,118),bottom,fontsize=12)
    path = write_pdf(tmp_path,draw)
    with pymupdf.open(path) as pdf:
        text = PageLayout(pdf[0]).text(pdf[0].rect,reconstruct_fractions=True)
    expected = (top if top.isalnum() else '('+top+')')+'/'+(bottom if bottom.isalnum() else '('+bottom+')')
    assert expected in text


def test_stacked_numbers_without_bar_are_not_fraction(tmp_path):
    path = write_pdf(tmp_path,lambda p:(p.insert_text((100,100),'81'),p.insert_text((100,118),'2401')))
    with pymupdf.open(path) as pdf:
        assert '81/2401' not in PageLayout(pdf[0]).text()


def test_wide_table_rule_is_not_fraction(tmp_path):
    path = write_pdf(tmp_path,lambda p:(p.insert_text((100,100),'81'),p.draw_line((90,105),(300,105)),p.insert_text((100,118),'2401')))
    with pymupdf.open(path) as pdf:
        assert '81/2401' not in PageLayout(pdf[0]).text()


def test_multi_character_exponent_keeps_one_power(tmp_path):
    def draw(p):
        p.insert_text((50,100),'5',fontsize=18)
        p.insert_text((61,94),'12',fontsize=10)
    path = write_pdf(tmp_path,draw)
    with pymupdf.open(path) as pdf:
        assert '5^(12)' in PageLayout(pdf[0]).text()


def raster(text='Mixed image code ZEBRA-927'):
    image = Image.new('RGB',(1200,220),'white')
    ImageDraw.Draw(image).text((20,60),text,font=ImageFont.load_default(size=42),fill='black')
    buffer = BytesIO()
    image.save(buffer,format='PNG')
    return buffer.getvalue()


@pytest.mark.parametrize('rotation',[0,90,180,270])
def test_mixed_native_image_region_gets_real_ocr_and_bounds(tmp_path,rotation):
    def draw(p):
        p.insert_text((30,40),'This page has sufficient native text but the code is inside a raster image.')
        p.insert_image(pymupdf.Rect(20,100,580,210),stream=raster())
        p.set_rotation(rotation)
    docs = extraction.extract_pdf(write_pdf(tmp_path,draw))
    assert any('ZEBRA' in d.page_content and '927' in d.page_content for d in docs)
    entry = evidence(docs)
    assert entry['native_characters'] > 40
    assert entry['ocr_used']
    assert entry['rotation'] == rotation
    for region in entry['regions']:
        for line in region['ocr_lines']:
            x0,y0,x1,y1 = line['bbox']
            assert 0 <= x0 < x1 <= entry['width']
            assert 0 <= y0 < y1 <= entry['height']


def test_ocr_failure_preserves_native_and_explicit_coverage(tmp_path,monkeypatch):
    def broken(*args):
        raise RuntimeError('OCR unavailable')
    monkeypatch.setattr(extraction,'_ocr_engine',lambda:broken)
    def draw(p):
        p.insert_text((30,40),'Native text survives OCR failure and retains searchable evidence.')
        p.insert_image(pymupdf.Rect(20,100,580,210),stream=raster())
    docs = extraction.extract_pdf(write_pdf(tmp_path,draw))
    assert 'Native text survives' in docs[0].page_content
    entry = evidence(docs)
    assert any(r['ocr_status']=='failed' for r in entry['regions'])
    assert entry['warnings']


def test_empty_ocr_result_is_complete_not_crash(tmp_path,monkeypatch):
    monkeypatch.setattr(extraction,'_ocr_engine',lambda:lambda _:SimpleNamespace(txts=None,scores=None,boxes=None))
    docs = extraction.extract_pdf(write_pdf(tmp_path,lambda p:p.insert_image(pymupdf.Rect(20,100,580,210),stream=raster())))
    assert evidence(docs)['regions'][0]['ocr_status']=='complete'
    assert json.loads(docs[0].metadata['pdf_summary'])['empty_pages']==[1]


def test_blank_page_is_preserved_with_render_and_no_ocr(tmp_path):
    docs = extraction.extract_pdf(write_pdf(tmp_path,lambda p:None))
    entry = evidence(docs)
    assert entry['regions']==[] and not entry['ocr_used']
    assert entry['raw_text']==''
    assert entry['visual_interpretation']=='not_required'


def test_encrypted_and_corrupt_pdfs_fail_explicitly(tmp_path):
    source = write_pdf(tmp_path,lambda p:p.insert_text((40,40),'Secret'))
    locked = tmp_path/'locked.pdf'
    with pymupdf.open(source) as pdf:
        pdf.save(locked,encryption=pymupdf.PDF_ENCRYPT_AES_256,owner_pw='owner',user_pw='secret')
    with pytest.raises(ValueError,match='Password-protected'):
        extraction.extract_pdf(locked)
    bad = tmp_path/'bad.pdf'
    bad.write_bytes(b'not a PDF')
    with pytest.raises(pymupdf.FileDataError):
        extraction.extract_pdf(bad)


def _multi_page_scanned_pdf(tmp_path, page_count):
    path = tmp_path/'scanned.pdf'
    with pymupdf.open() as pdf:
        for _ in range(page_count):
            page = pdf.new_page(width=600, height=500)
            page.insert_image(pymupdf.Rect(20, 100, 580, 210), stream=raster())
        pdf.save(path)
    return path


def test_pdf_over_ocr_page_cap_fails_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr(extraction, 'PDF_MAX_OCR_PAGES', 3)
    monkeypatch.setattr(extraction, '_ocr_engine',
        lambda: lambda _: SimpleNamespace(txts=[], scores=[], boxes=[]))
    path = _multi_page_scanned_pdf(tmp_path, 4)
    with pytest.raises(ValueError, match='pages that require OCR'):
        extraction.extract_pdf(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    asset_dir = extraction.DATA_DIR/'pdf_assets'/'v2'/digest
    assert not (asset_dir/'manifest.json').exists()
    assert not (asset_dir/'documents.json').exists()
    # A retry with the cap raised isn't blocked by any leftover partial state.
    monkeypatch.setattr(extraction, 'PDF_MAX_OCR_PAGES', 10)
    docs = extraction.extract_pdf(path)
    assert len(docs) == 4


def test_pdf_at_exactly_ocr_page_cap_succeeds(tmp_path, monkeypatch):
    monkeypatch.setattr(extraction, 'PDF_MAX_OCR_PAGES', 3)
    monkeypatch.setattr(extraction, '_ocr_engine',
        lambda: lambda _: SimpleNamespace(txts=[], scores=[], boxes=[]))
    path = _multi_page_scanned_pdf(tmp_path, 3)
    docs = extraction.extract_pdf(path)
    assert len(docs) == 3


def _multi_page_text_with_incidental_image_pdf(tmp_path, page_count):
    path = tmp_path/'text_with_logo.pdf'
    with pymupdf.open() as pdf:
        for _ in range(page_count):
            page = pdf.new_page(width=600, height=500)
            page.insert_text((30, 40),
                'This page has plenty of native text, well over the forty '
                'character threshold used to decide whether a page needs '
                'full-page OCR, so it should never be treated as a full_ocr page.')
            page.insert_image(pymupdf.Rect(20, 420, 120, 470), stream=raster())
        pdf.save(path)
    return path


def test_pdf_incidental_region_ocr_does_not_count_toward_page_cap(tmp_path, monkeypatch):
    # Region-level OCR on a small incidental image (e.g. a logo) on an
    # otherwise normal text page must not trip the full-page-OCR safety cap,
    # even across more pages than the cap allows.
    monkeypatch.setattr(extraction, 'PDF_MAX_OCR_PAGES', 3)
    monkeypatch.setattr(extraction, '_ocr_engine',
        lambda: lambda _: SimpleNamespace(txts=[], scores=[], boxes=[]))
    path = _multi_page_text_with_incidental_image_pdf(tmp_path, 5)
    docs = extraction.extract_pdf(path)
    assert len(docs) == 5
    for doc in docs:
        entry = json.loads(open(doc.metadata['evidence_path'], encoding='utf-8').read())
        assert entry['ocr_used']


def test_pdf_ocr_engine_cache_cleared_when_cap_trips(tmp_path, monkeypatch):
    calls = []

    def cache_clear():
        calls.append(1)

    def fake_engine():
        return lambda _: SimpleNamespace(txts=[], scores=[], boxes=[])
    fake_engine.cache_clear = cache_clear
    monkeypatch.setattr(extraction, 'PDF_MAX_OCR_PAGES', 3)
    monkeypatch.setattr(extraction, '_ocr_engine', fake_engine)
    path = _multi_page_scanned_pdf(tmp_path, 4)
    with pytest.raises(ValueError, match='pages that require OCR'):
        extraction.extract_pdf(path)
    assert calls == [1]


@pytest.mark.parametrize('strategy',['fixed','recursive','semantic'])
def test_table_row_stays_atomic_and_metadata_survives(strategy):
    doc = Document(page_content='Table 1, row 4. No.: (iv); Value: 81/2401; Base: [blank]',
                   metadata=dict(content_type='table',page=2,region_bbox='[1,2,3,4]',extraction_version=2,
                                 evidence_path='page-2.json',table_cells='[]'))
    chunks = get_chunker(strategy,120,20).chunk([doc],'doc','input.pdf')
    assert len(chunks)==1
    result = chunks[0].to_langchain_document()
    assert '81/2401' in result.page_content
    assert result.metadata['region_bbox']=='[1,2,3,4]'
    assert result.metadata['document_id']=='doc' and result.metadata['page']==2


def test_source_fraction_and_blank_table_regression(tmp_path):
    """Portable synthetic table; real corpus assertions live in the audit runner."""
    def draw(p):
        for x in (40,160,280,400):
            p.draw_line((x,50),(x,170))
        for y in (50,90,130,170):
            p.draw_line((40,y),(400,y))
        for x,y,t in [(50,75,'Row'),(170,75,'Base'),(290,75,'Value'),(50,115,'(i)'),(170,115,'3'),
                      (290,115,'81'),(50,155,'(iv)')]:
            p.insert_text((x,y),t)
        p.insert_text((310,143),'81',fontsize=10)
        p.draw_line((305,147),(335,147))
        p.insert_text((305,160),'2401',fontsize=10)
    docs = extraction.extract_pdf(write_pdf(tmp_path,draw))
    entry = evidence(docs)
    row = entry['tables'][0]['rows'][2]
    assert row[1]['state']=='blank' and row[1]['text']==''
    assert row[2]['text']=='81/2401'
    assert row[2]['raw_text'] != row[2]['text']
    assert any('Base: [blank]' in d.page_content and 'Value: 81/2401' in d.page_content for d in docs)


def test_native_duplicate_suppressed_but_low_confidence_retained_for_audit(tmp_path,monkeypatch):
    path = write_pdf(tmp_path,lambda p:p.insert_text((100,100),'NATIVE927',fontsize=12))
    result = SimpleNamespace(txts=['NATIVE927','uncertain'],scores=[.99,.2],
        boxes=[[[190,160],[350,160],[350,210],[190,210]],[[400,300],[500,300],[500,330],[400,330]]])
    monkeypatch.setattr(extraction,'_ocr_engine',lambda:lambda _:result)
    cache = tmp_path/'cache'
    cache.mkdir()
    with pymupdf.open(path) as pdf:
        lines = extraction._ocr_region(pdf[0],list(pdf[0].rect),PageLayout(pdf[0]),cache)
    assert lines[0]['status']=='duplicate_native'
    assert lines[1]['status']=='low_confidence'


def test_malformed_ocr_output_has_explicit_error(tmp_path,monkeypatch):
    result = SimpleNamespace(txts=['orphan'],scores=[],boxes=[])
    monkeypatch.setattr(extraction,'_ocr_engine',lambda:lambda _:result)
    path = write_pdf(tmp_path,lambda p:p.insert_image(pymupdf.Rect(20,100,580,210),stream=raster()))
    entry = evidence(extraction.extract_pdf(path))
    assert any(r['ocr_status']=='failed' and 'mismatched' in r['reason'] for r in entry['regions'])


def test_table_detection_failure_is_reported_without_erasing_text(tmp_path,monkeypatch):
    def fail(*args,**kwargs):
        raise RuntimeError('broken geometry')
    monkeypatch.setattr(pymupdf.Page,'find_tables',fail)
    docs = extraction.extract_pdf(write_pdf(tmp_path,lambda p:p.insert_text((50,50),'Keep native evidence')))
    assert docs[0].page_content=='Keep native evidence'
    assert 'Table extraction failed' in evidence(docs)['warnings'][0]


def test_merged_geometry_is_distinct_from_blank(tmp_path):
    def draw(p):
        for x in (40,160,280):
            p.draw_line((x,50),(x,170))
        for y in (50,90,170):
            p.draw_line((40,y),(280,y))
        p.draw_line((160,130),(280,130))
        for x,y,t in [(50,75,'Plant'),(170,75,'Value'),(50,115,'Merged plant'),(170,115,'One'),(170,155,'Two')]:
            p.insert_text((x,y),t)
    entry = evidence(extraction.extract_pdf(write_pdf(tmp_path,draw)))
    rows = entry['tables'][0]['rows']
    assert rows[2][0]['state']=='merged'
    assert rows[2][0]['merged_owner']==[1,0]


@pytest.mark.parametrize('strategy',['fixed','recursive','semantic'])
def test_long_table_row_retains_identity_and_evidence(strategy):
    doc = Document(page_content='Table 3, row 7. '+('Label: long table value; '*70),
        metadata=dict(content_type='table',page=3,table_cells='full structured evidence'))
    chunks = get_chunker(strategy,150,10).chunk([doc],'doc','table.pdf')
    assert len(chunks)>1
    assert all('Table 3, row 7.' in c.content for c in chunks)
    assert all(c.metadata['table_cells']=='full structured evidence' for c in chunks)


def test_evidence_api_reopens_only_registered_assets(tmp_path,monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from backend import api_v1,settings
    from backend.api_errors import APIError
    docs = extraction.extract_pdf(write_pdf(tmp_path,lambda p:p.insert_text((40,50),'Evidence text')))
    summary = json.loads(docs[0].metadata['pdf_summary'])
    monkeypatch.setattr(settings,'DATA_DIR',tmp_path/'data')
    monkeypatch.setattr(api_v1,'get_document_status',lambda identifier:dict(extraction_summary=summary) if identifier=='known' else None)
    app = FastAPI()
    app.include_router(api_v1.router)
    @app.exception_handler(APIError)
    async def error(request,exc):
        return exc.to_response()
    with TestClient(app) as client:
        assert client.get('/v1/documents/known/evidence/1').status_code==200
        result = client.get('/v1/documents/known/evidence/1/assets/page-1.png')
        assert result.status_code==200 and result.content.startswith(b'\x89PNG')
        for uri in ('/v1/documents/missing/evidence/1','/v1/documents/known/evidence/0',
                    '/v1/documents/known/evidence/2','/v1/documents/known/evidence/1/assets/manifest.json'):
            assert client.get(uri).status_code==404
        summary['extraction_version']=1
        assert client.get('/v1/documents/known/evidence/1').status_code==404


@pytest.mark.parametrize('rotation',[0,90,180,270])
def test_cropbox_offsets_keep_native_text_and_source_bounds(tmp_path,rotation):
    def draw(p):
        p.insert_text((80,100),'Visible cropped evidence')
        p.set_cropbox(pymupdf.Rect(30,40,570,460))
        p.set_rotation(rotation)
    docs = extraction.extract_pdf(write_pdf(tmp_path,draw))
    entry = evidence(docs)
    assert docs[0].page_content=='Visible cropped evidence'
    assert entry['width']==540 and entry['height']==420
    assert json.loads(docs[0].metadata['region_bbox'])==[0,0,540,420]


def test_multiple_pages_keep_physical_page_identity(tmp_path):
    path = tmp_path/'two-pages.pdf'
    with pymupdf.open() as pdf:
        for text in ('Physical first page','Physical second page'):
            pdf.new_page().insert_text((50,50),text)
        pdf.save(path)
    docs = extraction.extract_pdf(path)
    assert [(d.metadata['page'],d.page_content) for d in docs]==[(1,'Physical first page'),(2,'Physical second page')]
    assert all(d.metadata['page_count']==2 for d in docs)
    assert docs[0].metadata['evidence_path']!=docs[1].metadata['evidence_path']


def test_fully_blank_table_row_is_not_silently_discarded(tmp_path):
    def draw(p):
        for x in (40,160,280):
            p.draw_line((x,50),(x,170))
        for y in (50,90,130,170):
            p.draw_line((40,y),(280,y))
        for x,y,t in [(50,75,'Base'),(170,75,'Index'),(50,115,'3'),(170,115,'4')]:
            p.insert_text((x,y),t)
    docs = extraction.extract_pdf(write_pdf(tmp_path,draw))
    assert any('row 2.' in d.page_content and 'Base: [blank]' in d.page_content
               and 'Index: [blank]' in d.page_content for d in docs)


def test_horizontal_merged_cell_has_anchor_provenance(tmp_path):
    def draw(p):
        p.draw_rect(pymupdf.Rect(40,50,280,170))
        for y in (90,130):
            p.draw_line((40,y),(280,y))
        p.draw_line((160,50),(160,90))
        p.draw_line((160,130),(160,170))
        for x,y,t in [(50,75,'Left'),(170,75,'Right'),(50,115,'Merged across columns'),(50,155,'A'),(170,155,'B')]:
            p.insert_text((x,y),t)
    rows = evidence(extraction.extract_pdf(write_pdf(tmp_path,draw)))['tables'][0]['rows']
    assert rows[1][1]['state']=='merged' and rows[1][1]['merged_owner']==[1,0]


def test_same_pdf_reextracts_in_versioned_content_addressed_storage(tmp_path):
    path = write_pdf(tmp_path,lambda p:p.insert_text((50,50),'Stable evidence'))
    first = extraction.extract_pdf(path)
    second = extraction.extract_pdf(path)
    assert first[0].metadata['evidence_path']==second[0].metadata['evidence_path']
    assert '/v2/' in first[0].metadata['evidence_path'].replace('\\','/')
    assert evidence(first)==evidence(second)


def test_table_header_words_are_not_fraction_operands(tmp_path):
    path=write_pdf(tmp_path,lambda p:(p.insert_text((100,100),'Complete'),
        p.draw_line((98,105),(155,105)),p.insert_text((100,118),'Indices')))
    with pymupdf.open(path) as pdf:
        text=PageLayout(pdf[0]).text(pdf[0].rect,reconstruct_fractions=True)
    assert 'Complete' in text and 'Indices' in text
    assert '/' not in text


def test_graph_axis_and_separated_year_labels_are_not_fraction(tmp_path):
    def draw(p):
        p.draw_line((50,105),(240,105))
        for x,t in [(60,'2011'),(110,'2012'),(160,'2013'),(210,'2014')]:
            p.insert_text((x,100),t,fontsize=10)
        p.insert_text((142,118),'0',fontsize=10)
    path=write_pdf(tmp_path,draw)
    with pymupdf.open(path) as pdf:
        text=PageLayout(pdf[0]).text(pdf[0].rect,reconstruct_fractions=True)
    assert '2011' in text and '2014' in text
    assert '/' not in text


def test_unaligned_stacked_math_on_rule_is_not_guessed_as_fraction(tmp_path):
    path=write_pdf(tmp_path,lambda p:(p.insert_text((100,100),'1'),
        p.draw_line((98,105),(145,105)),p.insert_text((110,118),'12345')))
    with pymupdf.open(path) as pdf:
        assert '/' not in PageLayout(pdf[0]).text(pdf[0].rect,reconstruct_fractions=True)


def test_unstructured_numeric_rules_preserve_raw_layout_and_flag_review(tmp_path):
    def draw(p):
        p.insert_text((100,100),'81',fontsize=12)
        p.draw_line((98,105),(127,105))
        p.insert_text((100,118),'2401',fontsize=12)
    docs=extraction.extract_pdf(write_pdf(tmp_path,draw))
    assert '/' not in docs[0].page_content
    entry=evidence(docs)
    assert entry['potential_math_layout'] is True
    assert entry['math_normalization_scope']=='confirmed_table_cells_only'
    assert '81' in entry['raw_text'] and '2401' in entry['raw_text']


def test_superscript_fraction_operand_is_left_for_visual_review(tmp_path):
    def draw(p):
        p.insert_text((100,100),'6',fontsize=18)
        p.insert_text((111,94),'4',fontsize=10)
        p.draw_line((98,106),(120,106))
        p.insert_text((100,122),'6',fontsize=18)
        p.insert_text((111,116),'2',fontsize=10)
    path=write_pdf(tmp_path,draw)
    with pymupdf.open(path) as pdf:
        text=PageLayout(pdf[0]).text(pdf[0].rect,reconstruct_fractions=True)
    assert '6^(4)' in text and '6^(2)' in text
    assert '/' not in text
