"""Queue a prospective run after the complete versioned development execution."""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase6_accuracy'

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--after',required=True)
    parser.add_argument('--label',required=True);args=parser.parse_args()
    assert all(re.fullmatch('[a-z0-9_-]+',v)for v in (args.after,args.label))
    target=OUT/args.label;assert not (target/'withdrawn_before_execution.json').exists()
    start=time.monotonic()
    watcher=None;resource_log=None
    try:
        while time.monotonic()-start<3600:
            paths=[OUT/args.after/'development'/f'{scope}.json'for scope in ('filtered','combined')]
            if all(p.is_file() and len(json.loads(p.read_text(encoding='utf8')))==60 for p in paths):
                log=ROOT/f'phase6_{args.label}.log';assert not log.exists()
                resource_log=(ROOT/f'phase6_resources_{args.label}.log').open('w',encoding='utf8')
                watcher=subprocess.Popen([sys.executable,'evals/pdf_phase6_accuracy/resource_watch.py',
                    '--directory',args.label+'/resources'],cwd=ROOT,stdout=resource_log,stderr=resource_log)
                with log.open('w',encoding='utf8')as handle:
                    subprocess.run([sys.executable,'evals/pdf_phase6_accuracy/prospective.py','run','--label',args.label],
                        cwd=ROOT,stdout=handle,stderr=handle,check=True)
                print('Prospective requests completed; semantic review still required.',flush=True)
                break
            time.sleep(5)
        else:raise RuntimeError('Bounded wait expired before development completed')
    finally:
        resources=target/'resources';resources.mkdir(parents=True,exist_ok=True)
        (resources/'acceptance_resource_stop').write_text('Prospective runner finished or stopped')
        if watcher is not None:watcher.wait(timeout=15)
        if resource_log is not None:resource_log.close()
