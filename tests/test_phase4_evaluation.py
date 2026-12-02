import json
import pytest
from evals.pdf_phase4 import run


def test_resume_refuses_changed_source_without_overwriting_evidence(tmp_path):
    label=tmp_path/'attempt';label.mkdir()
    original=json.dumps({'pid':1,'sha256':{'backend/example.py':'old'}})
    (label/'source_hashes.json').write_text(original)
    with pytest.raises(RuntimeError,match='source'):
        run.validate_resume_source(label,{'pid':2,'sha256':{'backend/example.py':'new'}})
    assert (label/'source_hashes.json').read_text()==original


def test_resume_accepts_same_source_after_process_restart(tmp_path):
    (tmp_path/'source_hashes.json').write_text(json.dumps({'pid':1,'sha256':{'file':'same'}}))
    run.validate_resume_source(tmp_path,{'pid':2,'sha256':{'file':'same'}})


def test_unsealed_existing_results_cannot_be_resumed(tmp_path):
    (tmp_path/'filtered.json').write_text('[]')
    with pytest.raises(RuntimeError,match='source'):
        run.validate_resume_source(tmp_path,{'sha256':{'file':'same'}})
