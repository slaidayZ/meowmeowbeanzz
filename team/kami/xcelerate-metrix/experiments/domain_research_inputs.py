"""Guard the frozen case-specific research against stale feature reuse."""
import hashlib,json

def require_domain_inputs(root):
    expected=json.loads((root/'reports/domain_adaptation/input_fingerprint.json').read_text())
    for name,digest in expected.items():
        p=root/name
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Input changed since research audit: {name}. Rebuild and revalidate this experiment before reuse.')
