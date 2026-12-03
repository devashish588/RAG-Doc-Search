"""Sequential model evaluations with explicit version labels and persistent logs."""
import subprocess
import sys
import argparse
import os
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase6_accuracy'

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--label',default='attempt03');args=parser.parse_args()
    assert re.fullmatch('[a-z0-9_-]+',args.label)
    os.environ['PHASE6_SAFETY_LABEL']=args.label
    jobs=[(f'phase6_safety_{args.label}.log',['evals/pdf_phase6_accuracy/safety_controls.py']),
        (f'phase6_known_{args.label}.log',['evals/pdf_phase6_accuracy/run.py','--split','known_questions','--label',args.label]),
        (f'phase6_development_{args.label}.log',['evals/pdf_phase6_accuracy/run.py','--split','development','--label',args.label])]
    resources=OUT/f'resources_{args.label}';resources.mkdir(parents=True,exist_ok=True)
    resource_log=(ROOT/f'phase6_resources_{args.label}.log').open('w',encoding='utf8')
    watcher=subprocess.Popen([sys.executable,'evals/pdf_phase6_accuracy/resource_watch.py',
        '--directory',resources.name],cwd=ROOT,stdout=resource_log,stderr=resource_log)
    try:
        for name,args in jobs:
            print('Starting',name,flush=True)
            target=ROOT/name
            assert not target.exists(),'Preserve prior execution logs'
            with target.open('w',encoding='utf8') as log:
                subprocess.run([sys.executable,*args],cwd=ROOT,stdout=log,stderr=log,check=True)
            print('Completed',name,flush=True)
    finally:
        (resources/'acceptance_resource_stop').write_text('Sequential evaluation stopped')
        watcher.wait(timeout=15);resource_log.close()
