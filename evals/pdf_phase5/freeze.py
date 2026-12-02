"""Freeze acceptance before any held-out labels are opened."""
import hashlib
import json
import importlib.metadata as metadata
from pathlib import Path
from datetime import datetime,timezone
import httpx

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase5'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    target=OUT/'acceptance_freeze.json'
    assert not target.exists(), 'Acceptance freeze is immutable; do not overwrite'
    installed='\n'.join(sorted({d.metadata['Name']+'=='+d.version for d in metadata.distributions()},key=str.lower))+'\n'
    dependency=json.loads((OUT/'dependency_check.json').read_text())
    assert dependency['passed'], 'Dependency compatibility must pass before freezing'
    assert dependency['environment_sha256']==hashlib.sha256(installed.encode()).hexdigest(), 'Dependency check is stale'
    reviews=json.loads((OUT/'development_attempt02/manual_review.json').read_text(encoding='utf8'))
    assert len(reviews)==120 and all(r['verdict']=='pass'for r in reviews)
    for name in ('lifecycle.json','api_edges.json','controls/real_grounding_controls.json'):
        assert all(r['passed']for r in json.loads((OUT/name).read_text(encoding='utf8'))),name
    assert json.loads((OUT/'launcher_smoke.json').read_text())['passed']
    assert json.loads((OUT/'restart_persistence.json').read_text())['passed']
    running=json.loads((OUT/'running_source.json').read_text())
    files=list((ROOT/'backend').glob('*.py'))+list((ROOT/'frontend').glob('*'))+list((ROOT/'tests').glob('*.py'))+list((ROOT/'evals/pdf_phase5').glob('*.py'))
    files += list((ROOT/'tests').glob('*.cjs'))
    files += [ROOT/'requirements.txt',ROOT/'requirements-local-windows.lock.txt',ROOT/'pytest.ini',ROOT/'.env.example',ROOT/'docs/PHASE5_PLAN.md',ROOT/'scripts/run_local.ps1']
    hashes={str(p.relative_to(ROOT)):sha(p)for p in files if p.is_file()}
    assert all(hashes[name]==value for name,value in running['sha256'].items())
    registry=json.loads((OUT/'runtime_final/document_registry.json').read_text(encoding='utf8'))
    assert len(registry)==5 and all(r['status']=='complete'for r in registry.values())
    for record in registry.values():
        assert sha(Path(record['stored_path']))==record['content_hash'], 'Uploaded PDF changed'
    corpus_files=list((OUT/'runtime_final/uploads').glob('*.pdf'))
    corpus_files += [p for p in (OUT/'runtime_final/pdf_assets/v2').rglob('*') if p.is_file() and p.suffix in ('.json','.png')]
    corpus_hashes={str(p.relative_to(ROOT)):sha(p) for p in corpus_files}
    with httpx.Client(base_url='http://127.0.0.1:11435',timeout=10,trust_env=False) as client:
        model=next(m for m in client.get('/api/tags').json()['models'] if m['name']=='qwen3-vl:4b-instruct')
        version=client.get('/api/version').json()
    assert model['digest']=='84f7ed8042fa7cdbd902f7dcb7d0370e032095047cc3244179f263b77b5bc318'
    freeze=dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),source_sha256=hashes,
        running_source_sha256=running['sha256'],registry_sha256=sha(OUT/'runtime_final/document_registry.json'),
        visual_index_sha256=sha(OUT/'runtime_final/visual_index.json'),
        dependencies=installed,corpus_sha256=corpus_hashes,
        model=model,runtime=version,configuration=dict(num_gpu=37,num_batch=16,num_ctx=8192,
            grounding=True,dense_fetch_k=128,mode='hybrid',top_k=5,
            max_generation_contexts=5,generation_text_budget_bytes=7500),
        criteria=dict(min_full_credit_fraction=.9,max_unsupported_assertions=0,
            max_unrecovered_model_failures=0,median_seconds_under=15,p95_seconds_under=60,
            note='Manual factual/grounding review separate from automated provenance; preserve original blind failures, never tune on labels.'))
    target.write_text(json.dumps(freeze,indent=2),encoding='utf8')
    print('Acceptance frozen without opening held-out labels:',sha(target))

if __name__=='__main__':main()
