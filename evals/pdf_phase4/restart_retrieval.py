"""Fresh-process retrieval check for development-only distance questions."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

def child():
    os.environ['PYTHON_DOTENV_DISABLED']='1'
    os.environ['DATA_DIR']=str(ROOT/'data/local_debug/phase3/runtime')
    os.environ['FASTEMBED_CACHE_DIR']=str(ROOT/'data/local_debug/fastembed_cache')
    os.environ['ANONYMIZED_TELEMETRY']='False'
    dataset=ROOT/'evals/pdf_phase1/development.json'
    freeze=json.loads((dataset.parent/'freeze.json').read_text())
    assert hashlib.sha256(dataset.read_bytes()).hexdigest()==freeze['development_sha256']
    cases={c['id']:c for c in json.loads(dataset.read_text(encoding='utf-8'))}
    from backend.retrieval_dense import DenseRetriever
    retriever=DenseRetriever()
    rows=[]
    for identifier in ('w03','w04','w05'):
        results=retriever.search(cases[identifier]['question'],k=5)
        rows.append(dict(case_id=identifier,fetch_k=retriever.fetch_k,
            passed=any(r.source=='worst cases, 7th science.pdf' and r.metadata.get('page')==2 for r in results),
            top=[dict(source=r.source,page=r.metadata.get('page'),score=r.score)for r in results]))
    print(json.dumps(rows))

def main(label,restarts):
    import re
    assert re.fullmatch(r'[a-z0-9_-]+',label) and 1<=restarts<=20
    rows=[]
    for number in range(restarts):
        result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--child'],cwd=ROOT,
            capture_output=True,text=True,check=True,timeout=60)
        checks=json.loads(result.stdout.strip().splitlines()[-1])
        rows.append(dict(restart=number+1,checks=checks))
        print('Restart',number+1,'passed',sum(c['passed']for c in checks),'of',len(checks),flush=True)
    output=ROOT/'data/local_debug/phase4'/label/'retrieval_restarts.json'
    output.write_text(json.dumps(rows,indent=2),encoding='utf-8')
    assert all(c['passed']for row in rows for c in row['checks'])
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--child',action='store_true');parser.add_argument('--label',default='development_attempt08');parser.add_argument('--restarts',type=int,default=8)
    args=parser.parse_args();child() if args.child else main(args.label,args.restarts)
