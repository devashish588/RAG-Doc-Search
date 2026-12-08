"""Reuse provenance audit logic and additionally enforce the four-PDF scope."""
import argparse
import json
import re

from evals.pdf_phase8_four_pdf.config import OUT,PORT,included_names


def audit(label,split):
    directory=OUT/label if split=='prospective' else OUT/label/split
    for selected in ('filtered','combined'):
        rows=json.loads((directory/f'{selected}.json').read_text(encoding='utf8'))
        assert all(c['source']in included_names() for r in rows for c in r['response'].get('retrieved_chunks',[])), 'Excluded source leaked into retrieval'
    from evals.pdf_phase7_evidence import audit as shared
    shared.OUT,shared.PORT=OUT,PORT
    shared.audit(label,split)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--label',required=True)
    parser.add_argument('--split',choices=['development','known_questions','phase7_exposed','prospective'],required=True)
    args=parser.parse_args();assert re.fullmatch('[a-z0-9_-]+',args.label)
    audit(args.label,args.split)
