"""Bounded local resource sampling; coverage is explicit, never inferred."""
import json
import subprocess
import time
from datetime import datetime,timezone
from pathlib import Path
import psutil

OUT=Path(__file__).resolve().parents[2]/'data/local_debug/phase5'
def main():
    rows=[];start=time.monotonic()
    stop=OUT/'acceptance_resource_stop'
    assert not stop.exists(), 'Remove only this run marker before starting a new sampler'
    while time.monotonic()-start<7200 and not stop.exists():
        row=dict(utc=datetime.now(timezone.utc).isoformat(),ram_available_mib=psutil.virtual_memory().available//2**20)
        try:
            line=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free','--format=csv,noheader,nounits'],text=True,timeout=4).splitlines()[0]
            row['gpu_used_mib'],row['gpu_free_mib']=[int(v.strip())for v in line.split(',')]
        except (OSError,subprocess.SubprocessError,ValueError) as exc:
            row['gpu_error']=str(exc)
        rows.append(row)
        if len(rows)%10==0:
            (OUT/'acceptance_resources.json').write_text(json.dumps(dict(complete=False,observations=rows),indent=2))
        time.sleep(2)
    result=dict(complete=stop.exists(),sample_count=len(rows),seconds=round(time.monotonic()-start,2),
        min_ram_available_mib=min(r['ram_available_mib']for r in rows),
        max_gpu_used_mib=max((r['gpu_used_mib']for r in rows if 'gpu_used_mib'in r),default=None),
        min_gpu_free_mib=min((r['gpu_free_mib']for r in rows if 'gpu_free_mib'in r),default=None),observations=rows)
    result['max_sample_gap_seconds']=max((datetime.fromisoformat(b['utc']).timestamp()-datetime.fromisoformat(a['utc']).timestamp() for a,b in zip(rows,rows[1:])),default=0)
    (OUT/'acceptance_resources.json').write_text(json.dumps(result,indent=2))
    print({k:v for k,v in result.items() if k!='observations'})

if __name__=='__main__':main()
