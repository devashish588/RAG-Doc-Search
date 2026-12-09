"""Versioned local PDF extraction with explicit region coverage and provenance."""
import hashlib
import json
import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import pymupdf
from langchain_core.documents import Document

from backend.pdf_layout import PageLayout
from backend.evidence_structure import table_structure, caption_bindings
from backend.settings import DATA_DIR, PDF_MAX_OCR_PAGES

EXTRACTION_VERSION = 2


@lru_cache(maxsize=1)
def _ocr_engine():
    from rapidocr import RapidOCR
    return RapidOCR(params={"EngineConfig.onnxruntime.intra_op_num_threads": 1,
                            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                            # The arena pre-allocates and never releases memory per
                            # inference call (confirmed: ~75MB held after a single
                            # extraction here, unaffected by gc.collect()).
                            "EngineConfig.onnxruntime.enable_cpu_mem_arena": False})


def _write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def _text_with_superscripts(page, clip=None):
    return PageLayout(page).text(clip)


def _bounds(page):
    return page.rect * page.derotation_matrix


def _render(page, bbox, dpi=140):
    return page.get_pixmap(dpi=dpi, clip=pymupdf.Rect(bbox)*page.rotation_matrix, alpha=False)


def _norm(text):
    return re.sub(r'\W+', '', text).casefold()


def _ocr_region(page, bbox, layout, cache_dir):
    pix = _render(page, bbox)
    payload = pix.tobytes('png')
    cached = cache_dir/(hashlib.sha256(payload).hexdigest()+'.json')
    if cached.exists():
        lines = json.loads(cached.read_text(encoding='utf-8'))
    else:
        result = _ocr_engine()(payload)
        texts = list(result.txts) if result.txts is not None else []
        scores = list(result.scores) if result.scores is not None else []
        boxes = list(result.boxes) if result.boxes is not None else []
        if len(texts) != len(boxes) or len(texts) != len(scores):
            raise ValueError('OCR returned mismatched text/box/confidence lengths')
        lines = [dict(text=str(text), confidence=float(score), pixel_bbox=[float(min(p[0] for p in box)),
                 float(min(p[1] for p in box)),float(max(p[0] for p in box)),float(max(p[1] for p in box))])
                 for text,score,box in zip(texts,scores,boxes)]
        _write_json(cached,lines)
    rotated = pymupdf.Rect(bbox)*page.rotation_matrix
    output = []
    for line in lines:
        x0,y0,x1,y1 = line['pixel_bbox']
        rect = pymupdf.Rect(rotated.x0+x0*72/140,rotated.y0+y0*72/140,
                            rotated.x0+x1*72/140,rotated.y0+y1*72/140)*page.derotation_matrix
        rect &= _bounds(page)
        native = layout.text(rect)
        a,b = _norm(line['text']),_norm(native)
        duplicate = bool(a and b and (a == b or a in b or SequenceMatcher(None,a,b).ratio() >= .82))
        output.append(dict(line,bbox=list(rect),status='duplicate_native' if duplicate else
                           ('low_confidence' if line['confidence'] < .6 else 'accepted')))
    return output


def _regions(page):
    """Save raster and vector regions without inventing semantic figure types."""
    bounds = _bounds(page)
    regions, seen = [], set()
    boxes = [('image',pymupdf.Rect(image['bbox'])) for image in page.get_image_info()]
    boxes += [('vector',r) for r in page.cluster_drawings()]
    for kind,box in boxes:
        box = pymupdf.Rect(box) & bounds
        key = (kind,tuple(round(v,1) for v in box))
        if box.is_empty or box.width < 4 or box.height < 4 or key in seen:
            continue
        seen.add(key)
        regions.append(dict(kind=kind,bbox=list(box)))
    return regions


def _cached_documents(asset_dir: Path, digest: str) -> list[Document] | None:
    """Reuse a prior extraction of these exact PDF bytes, skipping OCR, table
    detection and page/region rendering entirely. None of that work depends
    on anything but the file's own content, so a content-hash cache hit is
    exactly the same result a fresh extraction would produce."""
    documents_path, manifest_path = asset_dir/'documents.json', asset_dir/'manifest.json'
    if not documents_path.is_file() or not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('schema_version') != EXTRACTION_VERSION or manifest.get('document_sha256') != digest:
            return None
        raw = json.loads(documents_path.read_text(encoding='utf-8'))
        return [Document(page_content=d['page_content'], metadata=d['metadata']) for d in raw]
    except (OSError, ValueError, KeyError):
        return None


def extract_pdf(path: Path) -> list[Document]:
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    root = DATA_DIR/'pdf_assets'/'v2'
    asset_dir,cache_dir = root/digest,root/'ocr_cache'
    asset_dir.mkdir(parents=True,exist_ok=True)
    cache_dir.mkdir(parents=True,exist_ok=True)
    cached = _cached_documents(asset_dir, digest)
    if cached is not None:
        return cached
    documents, pages, ocr_page_count = [], [], 0
    with pymupdf.open(path) as pdf:
        if pdf.needs_pass:
            raise ValueError('Password-protected PDF: provide an unlocked copy.')
        for index,page in enumerate(pdf):
            number = index+1
            layout = PageLayout(page)
            text = layout.text()
            raw = page.get_text(sort=True)
            bounds = _bounds(page)
            # line_boxes maps chunk-text offsets to regions on this page's
            # asset image, as fractions (0..1) of the page so the frontend
            # can place a highlight without any DPI/origin math. Only trusted
            # when it reproduces text() exactly; otherwise a chunk could point
            # at the wrong region of the page, which is worse than no highlight.
            lines_text, line_boxes = layout.lines()
            if lines_text != text:
                line_boxes = []
            for record in line_boxes:
                x0, y0, x1, y1 = record['bbox']
                record['bbox'] = [(x0-bounds.x0)/bounds.width, (y0-bounds.y0)/bounds.height,
                                   (x1-bounds.x0)/bounds.width, (y1-bounds.y0)/bounds.height]
            page_asset = asset_dir/f'page-{number}.png'
            _render(page,bounds,110).save(page_asset)
            evidence_path = asset_dir/f'page-{number}.json'
            images,drawings = len(page.get_image_info()),len(page.get_drawings())
            meta = dict(source=str(path),page=number,page_count=len(pdf),document_sha256=digest,
                        extraction_version=EXTRACTION_VERSION,content_type='text',
                        extraction_method='native_layout',image_count=images,vector_path_count=drawings,
                        page_asset=str(page_asset),evidence_path=str(evidence_path),
                        region_bbox=json.dumps(list(bounds)),coordinate_space='unrotated_pdf_points',
                        line_boxes=json.dumps(line_boxes))
            entry = dict(page=number,rotation=page.rotation,width=bounds.width,height=bounds.height,
                         native_characters=len(text),raw_text=raw,normalized_native_text=text,
                         unknown_glyphs=layout.warnings(text),image_count=images,vector_path_count=drawings,
                         page_asset=str(page_asset),evidence_path=str(evidence_path),ocr_used=False,
                         visual_interpretation='not_available' if images or drawings else 'not_required',
                         regions=[],tables=[],warnings=[])
            entry['math_normalization_scope']='confirmed_table_cells_only'
            # A potential-layout flag, not a claim that every rule is math.
            entry['potential_math_layout']=bool(layout.bars)
            meta['potential_math_layout']=entry['potential_math_layout']
            meta['math_normalization_scope']='confirmed_table_cells_only'
            regions = _regions(page)
            caption_bindings(page.get_text('blocks'),regions,bounds.width,bounds.height)
            full_ocr = len(text.strip()) < 40 and bool(images or drawings)
            if full_ocr:
                regions.insert(0,dict(kind='page_ocr',bbox=list(bounds)))
            supplemental = []
            for ri,region in enumerate(regions,1):
                region['id'] = f'p{number}-r{ri}'
                crop = asset_dir/f'page-{number}-region-{ri}.png'
                _render(page,region['bbox']).save(crop)
                region.update(asset=str(crop),native_text=layout.text(region['bbox']),
                              visual_interpretation='not_available',ocr_lines=[])
                if region.get('context_bbox'):
                    context_asset=asset_dir/f'page-{number}-region-{ri}-context.png'
                    _render(page,region['context_bbox']).save(context_asset)
                    region['context_asset']=str(context_asset)
                should_ocr = region['kind'] == 'page_ocr' or (not full_ocr and
                    (region['kind'] == 'image' or len(region['native_text'].strip()) < 40))
                if not should_ocr:
                    region.update(ocr_status='skipped',reason='covered_by_page_ocr' if full_ocr else 'native_text_available')
                else:
                    entry['ocr_used'] = True
                    try:
                        region['ocr_lines'] = _ocr_region(page,region['bbox'],layout,cache_dir)
                        region['ocr_status'] = 'complete'
                        for line in region['ocr_lines']:
                            if line['status'] == 'accepted' and line['text'].strip():
                                rect = pymupdf.Rect(line['bbox'])
                                if not any(_norm(line['text']) == _norm(old['text']) and
                                           (rect & pymupdf.Rect(old['bbox'])).get_area() > .5*rect.get_area()
                                           for old in supplemental):
                                    supplemental.append(dict(line,region_id=region['id'],asset=str(crop)))
                    except Exception as exc:
                        region.update(ocr_status='failed',reason=f'{type(exc).__name__}: {exc}')
                        entry['warnings'].append(f"OCR failed for {region['id']}")
                entry['regions'].append(region)
            entry['ocr_characters'] = sum(len(v['text']) for v in supplemental)
            if full_ocr:
                ocr_page_count += 1
                if ocr_page_count > PDF_MAX_OCR_PAGES:
                    getattr(_ocr_engine, 'cache_clear', lambda: None)()
                    raise ValueError(
                        f'This PDF has more than {PDF_MAX_OCR_PAGES} pages that require OCR, '
                        'which this deployment cannot process safely. Try a shorter document '
                        'or one with less scanned/image content.')
            if not text.strip() and supplemental:
                text = '\n'.join(v['text'] for v in supplemental)
                meta['extraction_method'] = 'local_ocr'
                meta['line_boxes'] = '[]'  # native line map no longer matches this text
            entry['extracted_characters'] = len(text)+entry['ocr_characters'] if meta['extraction_method'] != 'local_ocr' else len(text)
            documents.append(Document(page_content=text,metadata=dict(meta)))
            if meta['extraction_method'] != 'local_ocr':
                # Index coherent regions, not isolated axis labels/numbers.
                # Individual OCR boxes/scores remain in the evidence sidecar.
                for region in entry['regions']:
                    lines = sorted((v for v in supplemental if v['region_id']==region['id']),
                                   key=lambda v:(v['bbox'][1],v['bbox'][0]))
                    if lines:
                        documents.append(Document(page_content='\n'.join(v['text'] for v in lines),
                            metadata=dict(meta,content_type='image_text',extraction_method='local_region_ocr',
                                region_id=region['id'],region_asset=region['asset'],
                                region_bbox=json.dumps(region['bbox']),
                                ocr_mean_confidence=sum(v['confidence'] for v in lines)/len(lines))))
            try:
                tables = page.find_tables(strategy='lines_strict').tables
                for ti,table in enumerate(tables,1):
                    rows = []
                    for row_number,row in enumerate(table.rows):
                        cells = []
                        for ci,cell in enumerate(row.cells):
                            owner = None
                            if cell is None:
                                slots = [pymupdf.Rect(r.cells[ci]) for r in table.rows if r.cells[ci]]
                                if slots:
                                    slot = min(slots,key=lambda r:r.width)
                                    point = pymupdf.Point((slot.x0+slot.x1)/2,(row.bbox[1]+row.bbox[3])/2)
                                    for pr,previous in enumerate(table.rows):
                                        for pc,anchor in enumerate(previous.cells):
                                            if anchor and pymupdf.Rect(anchor).contains(point):
                                                owner = [pr,pc]
                            value = layout.text(cell,reconstruct_fractions=True) if cell else ''
                            cells.append(dict(column=ci+1,bbox=list(cell) if cell else None,
                                              raw_text=page.get_text(clip=cell) if cell else '',text=value,
                                              state='text' if value.strip() else ('blank' if cell else ('merged' if owner else 'missing_geometry')),
                                              merged_owner=owner,unknown_glyphs=layout.warnings(value)))
                        rows.append(cells)
                    if not rows:
                        continue
                    header=getattr(table,'header',None)
                    structure=table_structure(rows,getattr(header,'names',None),bool(getattr(header,'external',False)))
                    headers=[' / '.join(path) for path in structure['header_paths']]
                    crop = asset_dir/f'page-{number}-table-{ti}.png'
                    _render(page,table.bbox).save(crop)
                    heading = layout.text((bounds.x0,max(bounds.y0,table.bbox[1]-65),bounds.x1,table.bbox[1]))[-300:]
                    entry['tables'].append(dict(index=ti,bbox=list(table.bbox),headers=headers,rows=rows,
                                                 asset=str(crop),context=heading,structure=structure,
                                                 header_assumption=structure['header_basis']))
                    for offset,row in enumerate(structure['cells']):
                        rj=offset+structure['header_rows']
                        values=[c['text'] or ('[blank]' if c['state']=='blank' else '[missing geometry]') for c in row]
                        body = '; '.join(f'{headers[i] if i<len(headers) else f"Column {i+1}"}: {v}' for i,v in enumerate(values))
                        table_meta = dict(meta,content_type='table',extraction_method='native_table',
                                          table_index=ti,row_index=rj,region_bbox=json.dumps(list(table.rows[rj].bbox)),
                                          region_asset=str(crop),table_cells=json.dumps(row,ensure_ascii=False),
                                          table_header_paths=json.dumps(structure['header_paths'],ensure_ascii=False),
                                          table_header_basis=structure['header_basis'])
                        documents.append(Document(page_content=f'{heading}\nTable {ti}, row {rj}. {body}',metadata=table_meta))
            except Exception as exc:
                entry['warnings'].append(f'Table extraction failed: {type(exc).__name__}: {exc}')
            entry['table_count'] = len(entry['tables'])
            _write_json(evidence_path,entry)
            # Keep only what the manifest's summary and visual_ingestion.build_hints
            # need in memory for the rest of this (possibly 100+ page) document.
            # The full entry - every OCR line, table cell and duplicate raw_text -
            # is already on disk at evidence_path; re-reading it there is cheap,
            # holding it in RAM for every remaining page is not.
            pages.append(dict(page=entry['page'],width=entry['width'],height=entry['height'],
                extracted_characters=entry['extracted_characters'],ocr_used=entry['ocr_used'],
                table_count=entry['table_count'],visual_interpretation=entry['visual_interpretation'],
                warning_count=len(entry['warnings']),unknown_glyphs=bool(entry['unknown_glyphs']),
                potential_math_layout=entry['potential_math_layout'],page_asset=entry['page_asset'],
                evidence_path=entry['evidence_path'],normalized_native_text=entry['normalized_native_text'],
                regions=[dict(bbox=r['bbox'],native_text=r['native_text']) for r in entry['regions']]))
    summary = dict(extraction_version=EXTRACTION_VERSION,page_count=len(pages),
        text_pages=sum(p['extracted_characters']>0 for p in pages),ocr_pages=sum(p['ocr_used'] for p in pages),
        empty_pages=[p['page'] for p in pages if not p['extracted_characters']],
        table_count=sum(p['table_count'] for p in pages),
        visual_pages=sum(p['visual_interpretation']=='not_available' for p in pages),
        visual_semantics_complete=not any(p['visual_interpretation']=='not_available' for p in pages),
        warning_count=sum(p['warning_count'] for p in pages),
        unknown_glyph_pages=[p['page'] for p in pages if p['unknown_glyphs']],
        potential_math_layout_pages=[p['page'] for p in pages if p['potential_math_layout']],
        manifest_path=str(asset_dir/'manifest.json'))
    _write_json(asset_dir/'manifest.json',dict(schema_version=EXTRACTION_VERSION,document_sha256=digest,
                                             source=str(path),summary=summary,pages=pages))
    for document in documents:
        document.metadata['pdf_summary'] = json.dumps(summary)
    _write_json(asset_dir/'documents.json',
                [dict(page_content=d.page_content,metadata=d.metadata) for d in documents])
    if summary['ocr_pages']:
        # The loaded OCR models are the dominant memory cost of extraction
        # (confirmed: >100MB) and this worker may sit idle for a long time
        # before the next upload; don't keep them resident until then.
        getattr(_ocr_engine, 'cache_clear', lambda: None)()
    return documents
