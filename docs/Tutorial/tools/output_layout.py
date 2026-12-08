"""Select and combine saved tutorial figure displays with exact image provenance."""
import base64
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re


def _text(value):
    return ''.join(value) if isinstance(value, list) else str(value)


def _settings():
    root = Path(__file__).resolve().parents[1]
    path = root / 'assets/result_layout/20261208/manifest.json'
    return root, json.loads(path.read_text()) if path.exists() else dict(rules=[])


def _source(output):
    data = output.get('data', {})
    if 'image/svg+xml' in data:
        return _text(data['image/svg+xml']).encode()
    html = _text(data.get('text/html', ''))
    match = re.search(r'data:image/svg\+xml;base64,([A-Za-z0-9+/=\s]+)', html)
    return base64.b64decode(match[1]) if match else None


def layout_audit(outputs):
    """List matched display rules without changing the recorded output sequence."""
    _, manifest = _settings()
    rules = {rule['source_sha256']:rule for rule in manifest['rules']}
    matched = []
    for index, output in enumerate(outputs):
        payload = _source(output)
        key = hashlib.sha256(payload).hexdigest() if payload is not None else None
        if key in rules:
            matched.append(dict(output_index=index, **rules[key]))
    return matched


def layout_outputs(outputs):
    """Return presentation-only figure replacements while leaving source archives intact."""
    root, _ = _settings()
    rules = {rule['output_index']:rule for rule in layout_audit(outputs)}
    result = []
    for index, original in enumerate(outputs):
        rule = rules.get(index)
        if rule is None:
            result.append(deepcopy(original))
            continue
        if rule['operation'] == 'hide':
            continue
        if rule['operation'] != 'replace':
            raise ValueError('Unknown figure layout operation')
        relative = Path(rule['view'])
        view = (root / relative).resolve(strict=True)
        if relative.is_absolute() or '..' in relative.parts or not view.is_relative_to(root) or view.suffix != '.svg':
            raise ValueError('Combined figure must be a local tutorial SVG')
        content = view.read_bytes()
        if hashlib.sha256(content).hexdigest() != rule['view_sha256']:
            raise ValueError('Combined figure checksum differs from its layout receipt')
        output = deepcopy(original)
        url = 'data:image/svg+xml;base64,' + base64.b64encode(content).decode()
        output['data'] = {'image/svg+xml':[content.decode()],
                          'text/html':[f'<img alt="Combined liver results" src="{url}" style="display:block;width:100%;height:auto;margin:0 auto;">'],
                          'text/plain':['<IPython.core.display.SVG object>']}
        output.setdefault('metadata', {})['field_display_layout'] = dict(
            kind='presentation-only', operation='combine', executed=False,
            source_sha256=rule['source_sha256'], view=rule['view'], view_sha256=rule['view_sha256'])
        result.append(output)
    return result
