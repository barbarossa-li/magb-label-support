"""Assemble and check the distributed Ball Q archive; no external dependencies."""
from pathlib import Path
import hashlib, zipfile
root = Path(__file__).resolve().parent
out = root / 'Ball_Q_V23_reproduction.zip'
def check(p, h):
    if hashlib.sha256(p.read_bytes()).hexdigest() != h:
        raise RuntimeError(f'SHA-256 mismatch: {p}')
with out.open('wb') as f:
    for line in (root/'PARTS.sha256').read_text().splitlines():
        h, name = line.split()
        p = root/name
        check(p,h)
        f.write(p.read_bytes())
check(out,(root/'Ball_Q_V23_reproduction.sha256').read_text().split()[0])
with zipfile.ZipFile(out) as z:
    if z.testzip() is not None:
        raise RuntimeError('Invalid ZIP')
print('PASS: SHA-256 and ZIP integrity:',out)
