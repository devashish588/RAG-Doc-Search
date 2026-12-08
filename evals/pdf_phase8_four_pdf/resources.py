"""Reuse the established sampler only with a fresh Phase Seven destination."""
import argparse
from evals.pdf_phase8_four_pdf.config import OUT


if __name__=='__main__':
    import re
    parser=argparse.ArgumentParser();parser.add_argument('--label',required=True);args=parser.parse_args()
    assert re.fullmatch('[a-z0-9_-]+',args.label)
    from evals.pdf_phase5 import resources
    directory=OUT/'resources'/args.label;directory.mkdir(parents=True,exist_ok=True)
    assert not (directory/'acceptance_resources.json').exists()
    resources.OUT=directory;resources.main()
