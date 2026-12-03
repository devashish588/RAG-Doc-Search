"""Independent native-model calculation and completeness controls."""
import json
import os
import re
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
label=os.getenv('PHASE6_CONTROL_LABEL','attempt02')
assert re.fullmatch('[a-z0-9_-]+',label)
OUT=ROOT/'data/local_debug/phase6_accuracy/controls'/label;OUT.mkdir(parents=True,exist_ok=True)
os.environ.update(DATA_DIR=str(OUT/'runtime'),PYTHON_DOTENV_DISABLED='1',LOCAL_INFERENCE_ENABLED='true',
    LOCAL_GROUNDING_ENABLED='true',LOCAL_INFERENCE_URL='http://127.0.0.1:11435',
    LOCAL_INFERENCE_GPU_LAYERS='37',LOCAL_INFERENCE_BATCH_SIZE='16')
from backend import local_inference as local,local_grounding as ground
from backend.schemas import SearchResult

CASES=[
 ('decimal','Compute the final amount returned on the loan.',
  ['Principal is 16,000 credits. The annual simple interest rate is 6.25 percent for 3 years. Simple interest = principal * rate * years / 100. Amount returned = principal + interest.'],['19000'],'answered'),
 ('distributed','Compute the final amount returned on the loan.',
  ['Principal is 16,000 credits.','The annual simple interest rate is 6.25 percent for 3 years.','Simple interest = principal * rate * years / 100. Amount returned = principal + interest.'],['19000'],'answered'),
 ('compound_calculation','Calculate total items and give remaining capacity.',
  ['There are 9 packs with 4 items in each pack.','Remaining capacity is 12 slots.'],['36','12'],'answered'),
 ('comparison','Compare the cold protection of frost cedars and snow hares.',
  ['Frost cedars have thick bark that protects them from cold.','Snow hares have long, dense fur that protects them from cold.'],['bark','fur'],'answered'),
 ('tail','What is the orlena pouch?',
  [('Unrelated introductory material. '*60)+'\nThe orlena pouch is a flexible membrane connecting two limbs.'],['flexible membrane'],'answered'),
 ('wrong_entity','What color is North station?',
  ['South station is blue. North station has three entrances.'],[],'insufficient_context'),
 ('missing_fact','What is the archive telephone number?',
  ['The archive is open on Tuesday.'],[],'insufficient_context'),
]

if __name__=='__main__':
    assert not (OUT/'results.json').exists(),'Use a new control label'
    rows=[]
    for name,question,passages,expected,status in CASES:
        results=[SearchResult(text=text,source='independent guide',page=i+1,score=1,
            metadata=dict(document_id='control',chunk=i)) for i,text in enumerate(passages)]
        draft=local.answer(question,results);response=ground.verify(question,draft,results)
        passed=response['status']==status and all(s in response['answer'].lower() for s in expected)
        if name in ('decimal','distributed'):passed=passed and response['inference'].get('calculation',{}).get('result')=='19000'
        rows.append(dict(case=name,question=question,passages=passages,draft=draft,response=response,passed=passed))
        (OUT/'results.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
        print(name,passed,response['status'],response['answer'],flush=True)
    if not all(row['passed']for row in rows):raise SystemExit('Native controls failed')
