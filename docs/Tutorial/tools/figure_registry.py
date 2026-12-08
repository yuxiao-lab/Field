"""Resolve revised tutorial figure views against exact archived image hashes."""
import hashlib
import json
from pathlib import Path


def registered_figure(mime, payload):
    """Return a verified display image while leaving its recorded source untouched."""
    root = Path(__file__).resolve().parents[1]
    manifest = root / 'assets/figure_updates/20261208/manifest.json'
    if not manifest.is_file():
        return None
    entries = json.loads(manifest.read_text())['entries']
    key = hashlib.sha256(payload).hexdigest()
    matches = [entry for entry in entries
               if entry['source_mime'] == mime and entry['source_sha256'] == key]
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError('Ambiguous figure view registration')
    entry = matches[0]
    path = (root / entry['view']).resolve(strict=True)
    if not path.is_relative_to(root) or path.suffix != '.svg':
        raise ValueError('Revised figure must be an SVG inside the tutorial')
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != entry['view_sha256']:
        raise ValueError('Revised figure checksum differs from its manifest')
    return content, dict(operation='redraw_style', source_sha256=key,
                         view_sha256=entry['view_sha256'], view=entry['view'],
                         data_unchanged=True, executed=False)
