"""Versioned resource sampling using the established bounded local sampler."""
import argparse
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from evals.pdf_phase5 import resources

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--directory',required=True);args=parser.parse_args()
    base=(ROOT/'data/local_debug/phase6_accuracy').resolve();target=(base/args.directory).resolve()
    assert target.is_relative_to(base)
    target.mkdir(parents=True,exist_ok=True)
    assert not (target/'acceptance_resources.json').exists(),'Preserve prior resource observations'
    resources.OUT=target;resources.main()
