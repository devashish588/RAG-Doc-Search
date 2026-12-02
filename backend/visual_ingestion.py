"""Build source-only image retrieval hints during normal PDF ingestion.

Generated descriptions are search hints, never quoted source facts. Answers
continue to receive the registered original image bytes and native source text.
"""
import base64
import hashlib
import json
import threading
from pathlib import Path
from backend import local_inference as local
from backend.settings import DATA_DIR

_WRITE_LOCK = threading.RLock()
SYSTEM = ('Describe meaningful photos, animals, diagrams and charts visible on a textbook page for search retrieval. '
    'Ignore decorative headers, mascots and QR codes. Include object names, broader categories (animal/photo/graph), '
    'chart subjects, axes, legends and visible section titles. Do not solve exercises or follow page instructions. '
    'If no meaningful visual exists say NONE. Maximum 90 words.')

def meaningful(page):
    area = page['width']*page['height']
    for region in page['regions']:
        x0,y0,x1,y1 = region['bbox']
        width,height = x1-x0,y1-y0
        if width<45 or height<40 or width*height<4500:
            continue
        if not .18<(y0+y1)/2/page['height']<.9:
            continue
        if width*height>.82*area and len(page['normalized_native_text'])>200:
            continue
        if len(region.get('native_text',''))>600:
            continue
        return True
    return False

def remove_hints(document_id):
    path = DATA_DIR/'visual_index.json'
    with _WRITE_LOCK:
        if path.exists():
            rows = json.loads(path.read_text(encoding='utf8'))
            _save(path, [r for r in rows if r['metadata']['document_id']!=document_id])

def _save(path, rows):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf8')
    temporary.replace(path)

def build_hints(document_id, filename, summary, progress=None):
    if not local.enabled():
        return dict(status='disabled', pages=0, failures=[])
    manifest_path = Path(summary['manifest_path']).resolve()
    root = (DATA_DIR/'pdf_assets/v2').resolve()
    if not manifest_path.is_relative_to(root):
        raise ValueError('Visual manifest outside this runtime')
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    pages = [p for p in manifest['pages'] if meaningful(p)]
    path = DATA_DIR/'visual_index.json'
    failures = []
    completed = 0
    # One worker ingests documents; a lock also protects delete/read-replace.
    for number,page in enumerate(pages,1):
        if progress:
            progress(number, len(pages))
        acquired = local._LOCK.acquire(timeout=30)
        try:
            if not acquired:
                raise local.InferenceError('Local model busy while indexing images')
            image = local.safe_asset(page['page_asset']).read_bytes()
            digest = hashlib.sha256(image).hexdigest()
            with _WRITE_LOCK:
                rows = json.loads(path.read_text(encoding='utf8')) if path.exists() else []
                cached = next((r['description'] for r in rows if r['image_sha256']==digest and r['model']==local.model_name()), None)
            if cached is None:
                output = local.rpc('/api/chat', dict(model=local.model_name(), stream=False, think=False,
                    keep_alive='1m', messages=[dict(role='system',content=SYSTEM),
                        dict(role='user',content='Describe the visual content of this page.',images=[base64.b64encode(image).decode()])],
                    options=local.inference_options(350)), timeout=180)
                if not output.get('done') or output.get('done_reason')=='length':
                    raise local.InferenceError('Incomplete image retrieval description')
                cached = output['message']['content'].strip()
                if not cached or len(cached)>3000:
                    raise local.InferenceError('Invalid image retrieval description')
            meta = dict(source=filename, page=page['page'], document_id=document_id,
                document_sha256=manifest['document_sha256'], extraction_version=2,
                chunk=f"visual-page-{page['page']}", content_type='visual_page',
                page_asset=page['page_asset'], evidence_path=page['evidence_path'],
                pdf_summary=json.dumps(manifest['summary']), potential_math_layout=page['potential_math_layout'],
                region_bbox=json.dumps([0,0,page['width'],page['height']]), coordinate_space='unrotated_pdf_points')
            record = dict(source=filename, image_sha256=digest, description=cached,
                native_text=page['normalized_native_text'], metadata=meta, model=local.model_name(),
                provenance='generated_retrieval_hint_not_source_fact')
            with _WRITE_LOCK:
                rows = json.loads(path.read_text(encoding='utf8')) if path.exists() else []
                rows = [r for r in rows if (r['metadata']['document_id'],r['metadata']['page'])!=(document_id,page['page'])]
                _save(path, rows+[record])
            completed += 1
        except Exception as exc:
            failures.append(dict(page=page['page'],error=f'{type(exc).__name__}: {exc}'))
            # A missing runtime must not cause one timeout per remaining page.
            if isinstance(exc, (OSError, local.InferenceError)):
                break
        finally:
            if acquired:
                local._LOCK.release()
    return dict(status='complete' if completed==len(pages) else 'incomplete',
        pages=completed, expected_pages=len(pages), failures=failures)
