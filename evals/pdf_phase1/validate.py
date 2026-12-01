"""Validate frozen sources, split integrity, evidence bounds and gold arithmetic."""
import hashlib
import json
from collections import Counter
from fractions import Fraction
from math import gcd, lcm, isqrt
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).parent
OUT=ROOT/'data/local_debug/phase1'


def main():
    freeze=json.loads((HERE/'freeze.json').read_text())
    for name,key in [('development.json','development_sha256'),('held_out.json','held_out_sha256'),
                     ('split_manifest.json','split_manifest_sha256'),('RUBRIC.md','rubric_sha256')]:
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==freeze[key],name
    dev=json.loads((HERE/'development.json').read_text(encoding='utf-8'))
    held=json.loads((HERE/'held_out.json').read_text(encoding='utf-8'))
    assert len(dev)==60 and len(held)==40
    assert len({c['id'] for c in dev+held})==100
    assert Counter(c['category'] for c in dev+held)=={'text':20,'table':20,'math':20,'visual':15,'multi_passage':10,'unanswerable':15}
    assert not {e['page_cluster'] for c in dev for e in c['evidence']} & {e['page_cluster'] for c in held for e in c['evidence']}
    for c in dev+held:
        assert c['expected_answer'] and c['required_facts'] and c['rubric']
        assert bool(c['evidence'])==c['answerable']
        for e in c['evidence']:
            x0,y0,x1,y1=e['bbox_normalized']
            assert 0<=x0<x1<=1 and 0<=y0<y1<=1
    assert 2**8==256 and 5**4==625 and 3**4==81 and Fraction(3,7)**4==Fraction(81,2401)
    assert gcd(gcd(15,45),105)==15 and lcm(15,45,105)==315
    assert Fraction(60,10)*13==78 and Fraction(15*8,12)==10
    assert Fraction(3500*3,7)==1500 and Fraction(3500*4,7)==2000
    assert 50000+50000*12//100==56000
    assert 120000+Fraction(120000)*Fraction('8.5')*4/100==160800
    assert Fraction('3.5')*Fraction('4.2')/2==Fraction('7.35') and isqrt(7**2+24**2)==25
    assert sum(p*f for p,f in [(2,8),(3,15),(4,12),(5,2),(6,7),(7,3),(8,3)])==206
    assert Fraction(206,50)==Fraction('4.12')
    snapshot=json.loads((OUT/'production_snapshot.json').read_text())
    assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==value for name,value in snapshot.items()),'Production files changed during Phase 1'
    manifest=json.loads((OUT/'corpus_manifest.json').read_text(encoding='utf-8'))
    assert all(hashlib.sha256(Path(d['source_path']).read_bytes()).hexdigest()==d['sha256'] for d in manifest),'Original PDF modified'
    result_names=['filtered_dense','filtered_sparse','filtered_hybrid','filtered_hybrid_rerank','combined_hybrid']
    if all((OUT/f'{name}.json').exists() for name in result_names):
        requests=[r for name in result_names for r in json.loads((OUT/f'{name}.json').read_text(encoding='utf-8'))]
        assert len(requests)==300 and all(r['case_id'] in {c['id'] for c in dev} for r in requests)
    if (OUT/'results_seal.json').exists():
        seal=json.loads((OUT/'results_seal.json').read_text())
        assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==value for name,value in seal['sha256'].items()),'Sealed evaluation evidence changed'
    print('PASS: dataset hashes, 100-case coverage, 60/40 separation, evidence bounds, gold arithmetic, original PDF hashes and unchanged production snapshot.')


if __name__=='__main__':
    main()
