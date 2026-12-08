"""Run preserved synthetic controls plus the new Phase Eight failure classes."""
import argparse
import json
import re
import time

from evals.pdf_phase8_four_pdf.config import OUT,configure


def main(label):
    # The shared cases are independent text/image fixtures, never corpus PDFs.
    from evals.pdf_phase7_evidence import controls as shared
    shared.OUT,shared.configure=OUT,configure
    try:shared.main(label)
    except SystemExit as exc:print('Established control failures preserved:',exc,flush=True)
    directory=OUT/'controls'/label
    from backend import local_inference as local,local_grounding as ground
    from backend.schemas import SearchResult
    cases=[
      ('caret','Compute 7^5 divided by 7^3.',['The printed exercise is 7^(5) divided by 7^(3).'],['49']),
      ('implicit_difference','How many more violet tickets were sold on Sunday than Saturday?',
       ['Table 1, row 1. Day: Saturday; Violet: 46.','Table 1, row 2. Day: Sunday; Violet: 71.'],['25']),
      ('block_identity','In the example 5 to power 4, what are the base and index?',
       ['Diagram: Index 8 Base 2\n\nIn the number 5^(4), 5 is the base and 4 is the index.'],['5 is the base','4 is the index']),
      ('long_row','What balance is recorded for receipt ZX-809?',
       ['Table 2, row 3. Record: Cedar; '+'; '.join(f'Archive field {i}: unchanged'for i in range(16))+'; Receipt: ZX-809; Withdrawn: 450; Deposited: [blank]; Balance: 7650.'],['7650'])]
    rows=[]
    for name,question,passages,expected in cases:
        source=[SearchResult(text=t,source='independent guide',page=i+1,score=1,metadata={})for i,t in enumerate(passages)]
        start=time.monotonic();draft=local.answer(question,source);value=ground.verify(question,draft,source)
        passed=value['status']=='answered' and all(t.casefold()in value['answer'].casefold() for t in expected)
        rows.append(dict(case=name,question=question,draft=draft,response=value,passed=passed,seconds=time.monotonic()-start))
        (directory/'phase8_results.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
        print(name,passed,value['status'],value['answer'].encode('ascii','backslashreplace').decode(),flush=True)
    prior=json.loads((directory/'summary.json').read_text())
    prior.update(phase8_passed=sum(r['passed']for r in rows),phase8_total=len(rows))
    (directory/'phase8_summary.json').write_text(json.dumps(prior,indent=2));print(prior,flush=True)
    assert all(r['passed']for r in rows) and all(prior[k]==prior[k.replace('passed','total')]for k in ['native_passed','adversarial_passed','generation_passed'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--label',required=True);args=parser.parse_args()
    assert re.fullmatch('[a-z0-9_-]+',args.label);main(args.label)
