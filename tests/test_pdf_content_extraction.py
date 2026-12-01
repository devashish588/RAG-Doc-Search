"""Real extraction regressions, including OCR and geometry-based math text."""
from io import BytesIO

import pymupdf
from PIL import Image, ImageDraw, ImageFont

from backend.loaders import PDFLoader


def test_exponents_survive_native_extraction(tmp_path):
    path = tmp_path / 'exponent.pdf'
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((50, 70), '5', fontsize=18)
        page.insert_text((60, 64), '4', fontsize=10)
        page.insert_text((70, 70), '= 625', fontsize=18)
        pdf.save(path)
    docs = PDFLoader().load(path)
    assert '5^(4)' in docs[0].page_content
    assert '625' in docs[0].page_content
    assert docs[0].metadata['page'] == 1


def test_scan_is_ocr_read_and_visual_coverage_is_explicit(tmp_path):
    path = tmp_path / 'scan.pdf'
    image = Image.new('RGB', (1200, 300), 'white')
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=42)
    draw.text((30, 80), 'Emergency code is ORC-917.', fill='black', font=font)
    buffer = BytesIO()
    image.save(buffer, format='PNG')
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=150)
        page.insert_image(page.rect, stream=buffer.getvalue())
        pdf.save(path)
    docs = PDFLoader().load(path)
    assert 'ORC-917' in docs[0].page_content
    assert docs[0].metadata['extraction_method'] == 'local_ocr'
    import json
    summary = json.loads(docs[0].metadata['pdf_summary'])
    assert summary['ocr_pages'] == 1
    assert summary['text_pages'] == 1
    assert summary['visual_semantics_complete'] is False


def test_table_rows_retain_column_relationships_and_blank_cells(tmp_path):
    path = tmp_path / 'table.pdf'
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for x in (50, 180, 310):
            page.draw_line((x, 50), (x, 170))
        for y in (50, 90, 130, 170):
            page.draw_line((50, y), (310, y))
        for x, y, text in [(60, 75, 'Plant'), (190, 75, 'Root'),
                           (60, 115, 'Lotus'), (190, 115, 'Fibrous'), (60, 155, 'Cactus')]:
            page.insert_text((x, y), text)
        pdf.save(path)
    rows = [d for d in PDFLoader().load(path) if d.metadata['content_type'] == 'table']
    assert any('Plant: Lotus' in d.page_content and 'Root: Fibrous' in d.page_content for d in rows)
    assert any('Plant: Cactus' in d.page_content and 'Root: [blank]' in d.page_content for d in rows)
