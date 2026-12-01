"""Seal the completed baseline artifacts; repeat runs must use a new run tag."""
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase1'


def main():
    target=OUT/'results_seal.json'
    if target.exists():
        raise RuntimeError('Baseline is already sealed.')
    files=list(OUT.glob('*.json'))+list(OUT.glob('*.md'))
    files+=list((OUT/'contact_sheets').glob('*.jpg'))+list((OUT/'evidence_sheets').glob('*.jpg'))
    files+=list((ROOT/'evals/pdf_phase1').glob('*.py'))+list((ROOT/'evals/pdf_phase1').glob('*.json'))+list((ROOT/'evals/pdf_phase1').glob('*.md'))
    files += [ROOT/'docs/PHASE1_EVALUATION_REPORT.md']
    files += [ROOT/name for name in ['phase1_server.log','phase1_ingestion.log','phase1_ingestion_resume.log',
                                     'phase1_filtered_hybrid.log','phase1_other_modes.log','phase1_combined_hybrid.log',
                                     'phase1_software_regression.log']]
    hashes={str(path.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files if path.is_file() and path!=target}
    target.write_text(json.dumps({'sealed_at_utc':datetime.now(timezone.utc).isoformat(),
                                 'executed_development_requests':300,'executed_held_out_requests':0,
                                 'sha256':hashes},indent=2),encoding='utf-8')
    print('Sealed evidence files:',len(hashes))


if __name__=='__main__':
    main()
