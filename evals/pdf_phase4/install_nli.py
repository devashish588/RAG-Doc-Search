"""Download pinned official ONNX/tokenizer artifacts; never sends PDF content."""
import hashlib,json,time
from pathlib import Path
import httpx
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/local_debug/phase4/nli'
REPO='cross-encoder/nli-deberta-v3-small'
REVISION='fa2804872c3b4bd748f38c0185cc85775361e735'
FILES={
 'config.json':('blob','69a0f734d3ab525dc1eb951b46f1d0f7dd52230c'),
 'tokenizer.json':('blob','12cc2e86bad0e731393847b017b32a7405ebd4f8'),
 'tokenizer_config.json':('blob','734481711f0d172bd376a6d06c545286d58d8159'),
 'special_tokens_map.json':('blob','21ee423233314af53c84b2a229398f8b425672f5'),
 'onnx/model_quint8_avx2.onnx':('sha256','03c2221313dc0c3eac9cec1f746d1319d33f2c2901fcce1c0f08f4daac9b6dae')}

def digest(path,kind):
    if kind=='sha256':
        h=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(2**20),b''):h.update(block)
        return h.hexdigest()
    data=path.read_bytes();return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=True);manifest=dict(repo=REPO,revision=REVISION,files={})
    with httpx.Client(follow_redirects=True,timeout=180) as client:
        for name,(kind,expected) in FILES.items():
            path=OUT/name;path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists() or digest(path,kind)!=expected:
                part=path.with_suffix(path.suffix+'.part');count=0;last=-1
                with client.stream('GET',f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}') as response:
                    if response.status_code!=200:raise RuntimeError(f'Download failed for {name}: HTTP {response.status_code}')
                    with part.open('wb') as file:
                        for block in response.iter_bytes(2**20):
                            file.write(block);count+=len(block);bucket=count//(32*2**20)
                            if bucket!=last:print(name,round(count/2**20),'MB',flush=True);last=bucket
                assert digest(part,kind)==expected,'Downloaded artifact digest mismatch: '+name
                part.replace(path)
            manifest['files'][name]=dict(sha256=digest(path,'sha256'),bytes=path.stat().st_size)
            print('Verified',name,flush=True)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Pinned local NLI artifacts ready.',flush=True)
if __name__=='__main__':main()
