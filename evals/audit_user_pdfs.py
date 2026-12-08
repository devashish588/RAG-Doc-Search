"""Read-only source audit for the five user-supplied school PDFs."""
import hashlib
import json
from pathlib import Path

from pypdf import PdfReader

SOURCE = Path(r'C:\Users\hp\OneDrive\Desktop\MiTaWa')
NAMES = ['7th class General Science Mini Book.pdf',
         '7th class Mathematics Mini Book.pdf',
         '7th class Mathematics Performace Checker.pdf',
         '7th class Mathematics.pdf', 'worst cases, 7th science.pdf']
OUTPUT = Path(__file__).resolve().parents[1] / 'data/local_debug/user_corpus'


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index, name in enumerate(NAMES, 1):
        path = SOURCE / name
        reader = PdfReader(path)
        pages = []
        for page_number, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ''
            resources = page.get('/Resources', {})
            if hasattr(resources, 'get_object'):
                resources = resources.get_object()
            images = 0
            for obj in resources.get('/XObject', {}).get_object().values() if '/XObject' in resources else []:
                obj = obj.get_object()
                images += obj.get('/Subtype') == '/Image'
            pages.append({'page': page_number, 'characters': len(text.strip()),
                          'image_objects': images, 'text': text})
        record = {'id': f'pdf_{index}', 'filename': name, 'path': str(path),
                  'size_bytes': path.stat().st_size,
                  'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                  'page_count': len(pages),
                  'low_text_pages': [p['page'] for p in pages if p['characters'] < 40],
                  'pages_with_images': [p['page'] for p in pages if p['image_objects']],
                  'extracted_characters': sum(p['characters'] for p in pages)}
        (OUTPUT / f'pdf_{index}_pages.json').write_text(json.dumps(pages, indent=2, ensure_ascii=False), encoding='utf-8')
        manifest.append(record)
        print(json.dumps(record, ensure_ascii=True), flush=True)
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
