"""Restart only this evaluation's verified loopback application process."""
import json,subprocess,sys
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase4'
if __name__=='__main__':
    record=OUT/'running_source.json'
    if record.exists():
        pid=json.loads(record.read_text())['pid']
        try:
            process=psutil.Process(pid)
            command=' '.join(process.cmdline()).replace('\\','/')
            if 'evals/pdf_phase4/serve.py' not in command:
                raise RuntimeError('Recorded process does not match Phase Four app; refusing termination')
            process.terminate();process.wait(timeout=15)
        except psutil.NoSuchProcess:pass
    with (OUT/'server.log').open('ab') as log:
        process=subprocess.Popen([sys.executable,str(ROOT/'evals/pdf_phase4/serve.py')],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
    print('Started Phase Four application PID',process.pid)
