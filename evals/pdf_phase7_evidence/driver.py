"""Run both complete diagnostic sets sequentially with local resource samples."""
import argparse
import subprocess
import sys

from evals.pdf_phase7_evidence.config import ROOT,OUT


def main(label):
    resources=OUT/'resources'/label;resources.mkdir(parents=True,exist_ok=False)
    with (resources/'watch.log').open('x',encoding='utf8') as log:
        watcher=subprocess.Popen([sys.executable,'-m','evals.pdf_phase7_evidence.resources','--label',label],
            cwd=ROOT,stdout=log,stderr=log)
        try:
            for split in ('development','known_questions'):
                path=ROOT/f'phase7_{split}_{label}.log'
                with path.open('x',encoding='utf8') as output:
                    print('Starting',split,flush=True)
                    subprocess.run([sys.executable,'-m','evals.pdf_phase7_evidence.run','evaluate',
                        '--label',label,'--split',split],cwd=ROOT,stdout=output,stderr=output,check=True)
                subprocess.run([sys.executable,'-m','evals.pdf_phase7_evidence.audit','--label',label,
                    '--split',split],cwd=ROOT,check=True)
                print('Completed',split,flush=True)
        finally:
            (resources/'acceptance_resource_stop').write_text('Diagnostic execution finished')
            watcher.wait(timeout=20)


if __name__=='__main__':
    import re
    parser=argparse.ArgumentParser();parser.add_argument('--label',required=True);args=parser.parse_args()
    assert re.fullmatch('[a-z0-9_-]+',args.label)
    main(args.label)
