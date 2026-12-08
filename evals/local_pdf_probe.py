"""Repeatable HTTP PDF smoke test; only run against an isolated DATA_DIR."""
import argparse
import json
import time
from pathlib import Path

import httpx
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject


def text_pdf(path, lines):
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject({NameObject('/Type'): NameObject('/Font'),
                             NameObject('/Subtype'): NameObject('/Type1'),
                             NameObject('/BaseFont'): NameObject('/Helvetica')})
    page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
    stream = DecodedStreamObject()
    body = 'BT /F1 16 Tf 50 730 Td 24 TL\n'
    body += '\n'.join('(' + line.replace('(', r'\(').replace(')', r'\)') + ') Tj T*' for line in lines)
    stream.set_data((body + '\nET').encode('ascii'))
    page[NameObject('/Contents')] = writer._add_object(stream)
    writer.write(path)


def fixtures(root):
    root.mkdir(parents=True, exist_ok=True)
    text_pdf(root / 'text.pdf', ['Project Juniper has a launch code of JUN-482.', 'Project Juniper is managed by Mira.'])
    text_pdf(root / 'table.pdf', ['Quarter      Revenue USD      Cost USD', 'Q1              1200                 700', 'Q2              1800                 900', 'Revenue table for Project Cedar.'])
    image = Image.new('RGB', (1400, 700), 'white')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 42)
    draw.text((70, 100), 'Project Orchid emergency code is ORC-917.', fill='black', font=font)
    draw.text((70, 180), 'The safety officer is Leena.', fill='black', font=font)
    image.save(root / 'scanned.pdf', 'PDF', resolution=150)
    writer = PdfWriter()
    for name in ['text.pdf', 'table.pdf', 'scanned.pdf']:
        writer.append(PdfReader(root / name))
    writer.write(root / 'mixed.pdf')
    return [('text.pdf', 'What is the launch code for Project Juniper?', 'JUN-482'),
            ('table.pdf', 'What is Q2 revenue for Project Cedar?', '1800'),
            ('scanned.pdf', 'What is the emergency code for Project Orchid?', 'ORC-917'),
            ('mixed.pdf', 'Who is the safety officer for Project Orchid?', 'Leena')]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-url', default='http://127.0.0.1:9826')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / 'data/local_debug/probes'
    report = {'base_url': args.base_url, 'tests': []}
    with httpx.Client(base_url=args.base_url, timeout=90) as client:
        for endpoint in ['/', '/healthz', '/readyz']:
            response = client.get(endpoint)
            report[endpoint] = {'http_status': response.status_code}
            if endpoint != '/':
                report[endpoint]['body'] = response.json()
        for name, question, expected in fixtures(root):
            entry = {'file': name, 'question': question, 'expected': expected}
            with (root / name).open('rb') as file:
                response = client.post('/v1/ingest', files={'file': (name, file, 'application/pdf')})
            entry['upload_http_status'] = response.status_code
            entry['upload'] = response.json()
            if response.status_code == 202:
                doc_id = response.json()['document_id']
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    detail = client.get('/v1/documents/' + doc_id).json()
                    state = detail.get('document', {})
                    if state.get('status') in {'complete', 'indexed', 'failed'}:
                        break
                    time.sleep(0.5)
                entry['document'] = detail
                response = client.post('/v1/ask', json={'question': question, 'retrieval_mode': 'hybrid'})
                entry['ask_http_status'] = response.status_code
                entry['ask'] = response.json()
                entry['expected_in_answer'] = expected.lower() in response.json().get('answer', '').lower()
                entry['expected_in_retrieved'] = expected.lower() in json.dumps(response.json().get('retrieved_chunks', [])).lower()
            report['tests'].append(entry)
            (root / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            print(json.dumps({k: v for k, v in entry.items() if k not in {'ask', 'document'}}), flush=True)
    print('Report:', root / 'report.json')


if __name__ == '__main__':
    main()
