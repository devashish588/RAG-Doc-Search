"""Diagnose Phase Four on recorded unverified drafts, without reading held-out labels."""
import argparse,json,os,sys,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
os.environ['PYTHON_DOTENV_DISABLED']='1'
os.environ['DATA_DIR']=str(ROOT/'data/local_debug/phase3/runtime')
os.environ['LOCAL_INFERENCE_ENABLED']='true'
os.environ['LOCAL_GROUNDING_ENABLED']='true'
from backend import local_inference as local,local_grounding as ground
from backend.schemas import SearchResult
OUT=ROOT/'data/local_debug/phase4';OUT.mkdir(exist_ok=True)

def main(args):
    path=ROOT/'evals/pdf_phase1/development.json'
    freeze=json.loads((ROOT/'evals/pdf_phase1/freeze.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==freeze['development_sha256']
    cases={c['id']:c for c in json.loads(path.read_text(encoding='utf-8'))}
    rows=json.loads((ROOT/f'data/local_debug/phase3_revision/{args.scope}_hybrid.json').read_text(encoding='utf-8'))
    trace=[];original=local.rpc
    def capture(route,payload=None,**kwargs):
        value=original(route,payload,**kwargs)
        trace.append(dict(input_sha256=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest(),content=value.get('message',{}).get('content'),done_reason=value.get('done_reason'),prompt_eval_count=value.get('prompt_eval_count'),eval_count=value.get('eval_count')))
        return value
    local.rpc=capture
    records=[]
    for ident in args.ids:
        row=next(r for r in rows if r['case_id']==ident);response=row['response']
        results=[SearchResult(text=r['text'],source=r['source'],page=r['page'],score=r['score'],metadata=r['metadata']) for r in response['retrieved_chunks']]
        trace.clear();start=time.monotonic()
        value=ground.verify(cases[ident]['question'],dict(answer=response['answer'],mode=response['answer_mode'],status=response['status'],inference=response['inference']),results)
        records.append(dict(case_id=ident,scope=args.scope,response=value,calls=list(trace),seconds=round(time.monotonic()-start,3)))
        (OUT/f'{args.label}_{args.scope}.json').write_text(json.dumps(records,indent=2,ensure_ascii=False),encoding='utf-8')
        print(ident,value['status'],value['answer'].encode('ascii','backslashreplace').decode(),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scope',default='filtered',choices=['filtered','combined']);parser.add_argument('--label',default='saved');parser.add_argument('--ids',nargs='+',default=['s04','d52','d54','d55']);main(parser.parse_args())
