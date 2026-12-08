import shutil
import subprocess
from pathlib import Path
import pytest

def test_frontend_evidence_and_submit_lifecycle():
    node=shutil.which('node')
    if not node:
        pytest.skip('Node is required for the frontend contract test; browser acceptance runs separately')
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run([node,'tests/frontend_phase5.cjs'],cwd=root,capture_output=True,text=True,timeout=20)
    assert result.returncode==0,result.stdout+result.stderr
