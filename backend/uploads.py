"""Shared bounded upload writer; close handles before removing partial files."""
import hashlib
from pathlib import Path
from backend.api_errors import APIError

async def save_upload(upload, dest: Path, max_mb: int) -> str:
    written=0
    digest=hashlib.sha256()
    try:
        with dest.open('wb') as handle:
            while chunk:=await upload.read(1024*1024):
                written+=len(chunk)
                if written>max_mb*1024*1024:
                    raise APIError(code='FILE_TOO_LARGE',status_code=413,
                        message=f'File exceeds the {max_mb} MB limit.')
                digest.update(chunk)
                handle.write(chunk)
        return digest.hexdigest()
    except BaseException:
        # Windows cannot unlink a file while this writer's handle is open.
        # The with block has exited before cancellation or error cleanup.
        dest.unlink(missing_ok=True)
        raise
