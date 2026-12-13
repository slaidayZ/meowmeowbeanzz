"""Prevent silent reuse of frozen research features on changed data."""
from pathlib import Path
import json,hashlib

def require_case_inputs(root):
    expected=json.loads((root/'reports/pet_refinement/input_fingerprint.json').read_text())
    for name,digest in expected.items():
        path=root/name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Research inputs differ from the audited case: {name}. Rebuild and revalidate the research dataset before reuse.')
