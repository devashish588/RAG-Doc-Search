import asyncio
import hashlib
from pathlib import Path
import pytest
from backend import api_v1,main

class Upload:
    def __init__(self,chunks):self.chunks=iter(chunks)
    async def read(self,size):return next(self.chunks,b'')

@pytest.mark.parametrize('module',[api_v1,main])
def test_oversized_stream_closes_before_cleanup_and_reports_413(module,tmp_path,monkeypatch):
    monkeypatch.setattr(module,'MAX_UPLOAD_MB',1)
    path=tmp_path/'partial.pdf'
    with pytest.raises(Exception) as exc:
        asyncio.run(module._save_upload(Upload([b'a'*2**20,b'b']),path))
    assert exc.value.status_code==413
    assert not path.exists()

@pytest.mark.parametrize('module',[api_v1,main])
def test_exact_size_limit_keeps_correct_bytes_and_hash(module,tmp_path,monkeypatch):
    monkeypatch.setattr(module,'MAX_UPLOAD_MB',1)
    payload=b'a'*2**20;path=tmp_path/'valid.pdf'
    digest=asyncio.run(module._save_upload(Upload([payload]),path))
    assert digest==hashlib.sha256(payload).hexdigest() and path.read_bytes()==payload

@pytest.mark.parametrize('module',[api_v1,main])
def test_cancelled_upload_removes_its_partial_file(module,tmp_path):
    class CancelledUpload:
        count=0
        async def read(self,size):
            self.count+=1
            if self.count==1:return b'partial content'
            raise asyncio.CancelledError()
    path=tmp_path/'cancelled.pdf'
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(module._save_upload(CancelledUpload(),path))
    assert not path.exists()
