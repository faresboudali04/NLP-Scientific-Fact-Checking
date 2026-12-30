"""Fetch the original AI2 release. Extract only the required files."""
from pathlib import Path
import hashlib
import io
import tarfile
import urllib.request

URL = 'https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz'
SHA = '11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be'
if __name__ == '__main__':
    raw = urllib.request.urlopen(URL, timeout=120).read()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError('SciFact release changed. Review before using.')
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        for name in ['claims_train','claims_dev','corpus']:
            path = Path(__file__).parent / (name+'.jsonl')
            path.write_bytes(archive.extractfile('data/'+path.name).read())
            print(path.name)
