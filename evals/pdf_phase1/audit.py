"""Phase-one read-only structural audit, fingerprints and visual contact sheets."""
import hashlib
import json
import re
import sys
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / 'data/local_debug/phase1'
SOURCES = Path(r'C:\Users\hp\OneDrive\Desktop\MiTaWa')
NAMES = ['7th class General Science Mini Book.pdf', '7th class Mathematics Mini Book.pdf',
         '7th class Mathematics Performace Checker.pdf', '7th class Mathematics.pdf',
         'worst cases, 7th science.pdf']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if (ARTIFACTS / 'results_seal.json').exists():
        raise RuntimeError('Phase 1 evidence is sealed; use a new versioned audit directory.')
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS / 'contact_sheets').mkdir(exist_ok=True)
    records = []
    fingerprints = {}
    for index, name in enumerate(NAMES, 1):
        path = SOURCES / name
        pages = []
        contact = None
        with pymupdf.open(path) as pdf:
            for offset, page in enumerate(pdf):
                text = page.get_text(sort=True)
                # Blank/short pages are fingerprinted by pixels, not empty text.
                normalized = ''.join(re.findall(r'\w+', text.lower()))
                if len(normalized) >= 100:
                    fingerprint = hashlib.sha256(normalized.encode()).hexdigest()
                else:
                    fingerprint = hashlib.sha256(page.get_pixmap(matrix=pymupdf.Matrix(.3, .3)).samples).hexdigest()
                key = f'pdf_{index}:{offset + 1}'
                fingerprints.setdefault(fingerprint, []).append(key)
                table_boxes = [list(t.bbox) for t in page.find_tables(strategy='lines_strict').tables]
                page_dict = page.get_text('dict', flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
                superscripts = sum(bool(s['flags'] & 1) and bool(s['text'].strip())
                                   for b in page_dict['blocks'] if b['type'] == 0
                                   for line in b['lines'] for s in line['spans'])
                printed = [line.strip() for line in text.splitlines() if re.fullmatch(r'\d{1,3}', line.strip())]
                pages.append({'page_id': key, 'physical_page': offset + 1, 'width': page.rect.width,
                              'height': page.rect.height, 'rotation': page.rotation,
                              'native_characters': len(text.strip()), 'image_count': len(page.get_images()),
                              'vector_paths': len(page.get_drawings()), 'table_boxes': table_boxes,
                              'superscript_spans': superscripts, 'page_label_candidates': printed,
                              'fingerprint': fingerprint, 'text': text})
                if offset % 24 == 0:
                    contact = Image.new('RGB', (1600, 1450), '#dddddd')
                pix = page.get_pixmap(matrix=pymupdf.Matrix(.38, .38), alpha=False)
                thumb = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
                thumb.thumbnail((250, 320))
                cell = offset % 24
                x, y = (cell % 6) * 266, (cell // 6) * 360
                contact.paste(thumb, (x, y + 24))
                ImageDraw.Draw(contact).text((x + 4, y + 4), f'PDF {index} physical page {offset + 1}', fill='black')
                if cell == 23 or offset == len(pdf) - 1:
                    contact.save(ARTIFACTS / 'contact_sheets' / f'pdf_{index}_{offset // 24 + 1}.jpg')
            records.append({'document_id': f'pdf_{index}', 'filename': name, 'source_path': str(path),
                            'sha256': sha(path), 'size_bytes': path.stat().st_size,
                            'encrypted': pdf.is_encrypted, 'page_count': len(pdf), 'pages': pages})
        print(name, len(pages), flush=True)
    duplicate_groups = [group for group in fingerprints.values() if len(group) > 1]
    (ARTIFACTS / 'corpus_manifest.json').write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding='utf-8')
    (ARTIFACTS / 'duplicate_pages.json').write_text(json.dumps(duplicate_groups, indent=2), encoding='utf-8')
    source_paths = sorted((ROOT / 'backend').glob('*.py')) + sorted((ROOT / 'frontend').glob('*'))
    snapshot = {str(p.relative_to(ROOT)): sha(p) for p in source_paths if p.is_file()}
    snapshot['requirements.txt'] = sha(ROOT / 'requirements.txt')
    (ARTIFACTS / 'production_snapshot.json').write_text(json.dumps(snapshot, indent=2))
    print('Duplicate page groups:', len(duplicate_groups), flush=True)


if __name__ == '__main__':
    main()
