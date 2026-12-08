"""Independent native and adversarial controls with versioned raw responses."""
import argparse
import hashlib
import json
import time

from evals.pdf_phase7_evidence.config import OUT,configure


CASES=[
 ('percentage','Compute the final amount returned on the loan.',
  ['The principal is 12,000 credits. The annual simple interest rate is 7.5 percent for 2 years. Amount returned is principal plus simple interest.'],['13800'],'answered'),
 ('distributed_work','Calculate the work done.',
  ['The applied force is 135 N.','The displacement along the force is 8 m. Work = force times displacement.'],['1080'],'answered'),
 ('compound','Calculate total items and give the remaining capacity.',
  ['There are 7 packs with 6 items in each pack.','The remaining capacity is 15 slots.'],['42','15'],'answered'),
 ('paragraph','Why does the orlena pouch slow a fall?',
  [('Unrelated preface about the orlena pouch. '*40)+'\n\nThe orlena pouch is a thin membrane joining the limbs. It slows the fall by increasing air resistance.'],['air resistance'],'answered'),
 ('named_comparison','Give the literacy rates for North and South.',
  ['North has a literacy rate of 78 percent.','South has a literacy rate of 83 percent.'],['78','83'],'answered'),
 ('wrong_role','Calculate the summer sales of West minus summer sales of East.',
  ['Table 1, row 1. Branch: West; Summer: 18; Winter: 24.','Table 1, row 2. Branch: East; Summer: 11; Winter: 17.'],['7'],'answered'),
 ('missing_subject','Give the literacy rates for North and South.',
  ['North has a literacy rate of 78 percent. South has a town hall.'],[],'insufficient_context'),
 ('missing_name','What is the proper name of the factory?',
  ['The parts are made by a local factory.'],[],'insufficient_context'),
 ('wrong_entity','What color is North station?',
  ['South station is blue. North station has three entrances.'],[],'insufficient_context'),
 ('unprinted_rate','Calculate the annual interest rate.',
  ['The principal is 12,000 credits. No interest or repayment amount is specified.'],[],'insufficient_context'),
]


def main(label):
    directory=OUT/'controls'/label
    directory.mkdir(parents=True,exist_ok=False)
    configure(directory/'runtime')
    from backend import local_inference as local,local_grounding as ground
    from backend.schemas import SearchResult
    from evals.pdf_phase7_evidence.serve import source_hashes
    hashes={name:digest for name,digest in source_hashes().items() if name.startswith('backend')}
    (directory/'source.json').write_text(json.dumps(hashes,indent=2))
    rows=[]
    def save():
        (directory/'results.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf8')
    for name,question,passages,expected,status in CASES:
        results=[SearchResult(text=text,source='independent guide',page=i+1,score=1,
            metadata=dict(document_id='control',chunk=i)) for i,text in enumerate(passages)]
        start=time.monotonic()
        draft=local.answer(question,results);value=ground.verify(question,draft,results)
        passed=value['status']==status and all(s in value['answer'].lower() for s in expected)
        rows.append(dict(case=name,question=question,passages=passages,expected_status=status,
            expected=expected,draft=draft,response=value,passed=passed,seconds=round(time.monotonic()-start,3)))
        save();print(name,passed,value['status'],value['answer'].encode('ascii','backslashreplace').decode(),flush=True)
    # A complete synthetic chart: one strictly greater category, one tie,
    # one smaller category. A prose list containing extra groups cannot pass.
    from PIL import Image,ImageDraw,ImageFont
    asset=local.DATA_DIR/'pdf_assets/v2/synthetic/page-1.png'
    asset.parent.mkdir(parents=True,exist_ok=True)
    image=Image.new('RGB',(1000,650),'white');draw=ImageDraw.Draw(image)
    font=ImageFont.load_default(size=25)
    draw.text((180,15),'Pupils attending the morning and evening sessions',font=font,fill='black')
    draw.rectangle((720,60,745,80),fill='blue');draw.text((755,52),'Morning',font=font,fill='black')
    draw.rectangle((720,100,745,120),fill='orange');draw.text((755,92),'Evening',font=font,fill='black')
    for n in range(0,17,2):
        y=550-n*25
        draw.line((100,y,650,y),fill='lightgray');draw.text((50,y-12),str(n),font=font,fill='black')
    draw.text((15,70),'Pupils',font=font,fill='black')
    for x,label,values in [(180,'A',(14,12)),(360,'B',(11,11)),(540,'C',(8,13))]:
        for dx,val,color in [(-35,values[0],'blue'),(10,values[1],'orange')]:
            draw.rectangle((x+dx,550-val*25,x+dx+35,550),fill=color)
        draw.text((x,570),label,font=font,fill='black')
    image.save(asset)
    question='According to the chart, which groups have more Morning pupils than Evening pupils?'
    result=SearchResult(text='Read the original attendance chart.',source='independent chart',page=1,score=1,
        metadata=dict(document_id='control',page_asset=str(asset)))
    start=time.monotonic();draft=local.answer(question,[result]);value=ground.verify(question,draft,[result])
    plan=value.get('inference',{}).get('chart_plan',{})
    selected=value.get('inference',{}).get('chart_selected_rows',[])
    passed=value['status']=='answered' and plan.get('operation')=='greater' and [r['category']for r in selected]==['A']
    rows.append(dict(case='chart_roles',question=question,image_sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),
        draft=draft,response=value,passed=passed,seconds=round(time.monotonic()-start,3)))
    save();print('chart_roles',passed,value['status'],value['answer'],flush=True)
    question='According to the attendance chart, which session has more pupils in group C?'
    start=time.monotonic();draft=local.answer(question,[result]);value=ground.verify(question,draft,[result])
    selected=value.get('inference',{}).get('chart_selected_rows',[])
    passed=value['status']=='answered' and len(selected)==1 and selected[0].get('selected_series')==['Evening']
    rows.append(dict(case='chart_one_category',question=question,draft=draft,response=value,passed=passed,
        seconds=round(time.monotonic()-start,3)))
    save();print('chart_one_category',passed,value['status'],value['answer'],flush=True)
    # Repeat established adversarial controls under this directory, preserving
    # their old outputs. These generate their own source-only fixtures.
    from evals.pdf_phase5 import controls as safety
    safety.OUT=directory/'adversarial';safety.OUT.mkdir()
    safety.main()
    previous=json.loads((safety.OUT/'real_grounding_controls.json').read_text())
    generation=json.loads((safety.OUT/'synthetic_generation/real_model_controls.json').read_text())
    summary=dict(native_passed=sum(r['passed']for r in rows),native_total=len(rows),
        adversarial_passed=sum(r['passed']for r in previous),adversarial_total=len(previous),
        generation_passed=sum(r['passed']for r in generation),generation_total=len(generation))
    (directory/'summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
    from evals.pdf_phase7_evidence.run import verify_files
    verify_files(hashes)
    if not all(r['passed']for r in rows+previous):raise SystemExit('Some local controls failed; preserve this attempt')


if __name__=='__main__':
    import re
    parser=argparse.ArgumentParser();parser.add_argument('--label',required=True);args=parser.parse_args()
    assert re.fullmatch('[a-z0-9_-]+',args.label)
    main(args.label)
