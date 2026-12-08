"""Semantic review ledger: reuse identical reviewed bodies, require explicit new judgements."""
import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase2'
BASE=ROOT/'data/local_debug/phase1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def normalized(text):
    return ' '.join(re.sub(r'\[\d+\]','',text).split())


def review(finalize=False,scopes=('filtered','combined')):
    cases={c['id']:c for c in read(ROOT/'evals/pdf_phase1/development.json')}
    manual=read(OUT/'manual_judgements.json') if (OUT/'manual_judgements.json').exists() else {}
    reviewed,pending=[],[]
    filtered_bodies={}
    for scope in scopes:
        baseline={r['case_id']:r for r in read(BASE/f'{scope}_hybrid.json')}
        grades={r['case_id']:r for r in read(BASE/f'{scope}_hybrid_review.json')}
        for record in read(OUT/f'{scope}_hybrid.json'):
            identifier=record['case_id']
            key=scope+'.'+identifier
            case=cases[identifier]
            response=record['response']
            before=baseline[identifier]['response']
            if key in manual:
                grade=manual[key]
                basis='Assistant reviewed changed response against checked original source facts.'
            elif response['status']==before['status'] and normalized(response['answer'])==normalized(before['answer']):
                grade=dict(outcome=grades[identifier]['outcome'],rationale=grades[identifier]['rationale'])
                basis='Answer body and status unchanged from Phase One source-reviewed answer, ignoring citation numbers/whitespace.'
            elif response['status']=='insufficient_context':
                grade=dict(outcome='incorrect' if case['answerable'] else 'correct',
                           rationale='False refusal of a source-answerable question.' if case['answerable'] else 'Correct refusal of a source-insufficient question.')
                basis='Answerability checked against frozen source-reviewed case.'
            elif scope=='combined' and (identifier,response['status'],normalized(response['answer'])) in filtered_bodies:
                grade=filtered_bodies[(identifier,response['status'],normalized(response['answer']))]
                basis='Answer body/status identical to source-adjudicated Phase Two filtered result; citation/provenance assessed separately.'
            else:
                pending.append(dict(key=key,question=case['question'],expected=case['expected_answer'],
                                    answer=response['answer'],status=response['status']))
                continue
            assert grade['outcome'] in ('correct','partial','incorrect')
            if scope=='filtered':
                filtered_bodies[(identifier,response['status'],normalized(response['answer']))]=grade
            confidence=response.get('confidence') or {}
            high=confidence.get('level')=='high' or (confidence.get('score') or 0)>=.75
            reviewed.append(dict(case_id=identifier,scope=scope,answerable=case['answerable'],
                outcome=grade['outcome'],rationale=grade['rationale'],review_basis=basis,
                response_sha256=hashlib.sha256(json.dumps(response,sort_keys=True).encode()).hexdigest(),
                high_confidence_incorrect=grade['outcome']=='incorrect' and response['status']=='answered' and high,
                false_refusal=case['answerable'] and response['status']=='insufficient_context'))
    (OUT/'pending_review.json').write_text(json.dumps(pending,indent=2,ensure_ascii=False),encoding='utf-8')
    if finalize:
        assert not pending, f'{len(pending)} changed responses need source-based review'
        assert len(reviewed)==120
        summary={}
        for scope in ('filtered','combined'):
            selected=[r for r in reviewed if r['scope']==scope]
            positives=[r for r in selected if r['answerable']]
            negatives=[r for r in selected if not r['answerable']]
            summary[scope]=dict(answerable_correct=sum(r['outcome']=='correct' for r in positives),
                answerable_partial=sum(r['outcome']=='partial' for r in positives),answerable_total=len(positives),
                unanswerable_correct=sum(r['outcome']=='correct' for r in negatives),unanswerable_total=len(negatives),
                high_confidence_incorrect=sum(r['high_confidence_incorrect'] for r in selected),
                false_refusals=sum(r['false_refusal'] for r in selected))
        (OUT/'semantic_review.json').write_text(json.dumps(dict(summary=summary,records=reviewed),indent=2),encoding='utf-8')
        chosen={'s04','m04','m05','i01','i05','i06','d45','d46','b05','w08','d49','d50','d57','d60'}
        (OUT/'target_review.json').write_text(json.dumps([r for r in reviewed if r['case_id'] in chosen],indent=2),encoding='utf-8')
        print(json.dumps(summary,indent=2))
    else:
        print('Already adjudicated:',len(reviewed),'Changed answers requiring review:',len(pending))
        for record in pending:
            print(json.dumps(record,ensure_ascii=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--finalize',action='store_true')
    parser.add_argument('--scope',choices=['filtered','combined','both'],default='both')
    args=parser.parse_args()
    review(args.finalize,('filtered','combined') if args.scope=='both' else (args.scope,))
