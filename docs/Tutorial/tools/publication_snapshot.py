"""Verify portable, already-rendered output snapshots independently of raw archives.

Snapshots are publication artifacts, not evidence of a new model execution. Their
receipts preserve the recorded execution identity and original notebook digest.
"""
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
from publication_paths import publication_code, PATH_ALIASES


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _json_sha(value):
    return _sha(json.dumps(value, sort_keys=True, ensure_ascii=False).encode())


def manifest_path(root, example):
    return Path(root) / 'examples' / example / 'publication' / 'manifest.json'


def restore_publication(root, example, cells):
    """Restore a checked publication view; return None if no snapshot is supplied."""
    root = Path(root).resolve()
    receipt = manifest_path(root, example)
    if not receipt.is_file():
        return None
    manifest = json.loads(receipt.read_text())
    if (manifest.get('schema_version') != 1 or manifest.get('kind') != 'publication-output-snapshot'
            or manifest.get('model_execution_performed') is not False):
        raise ValueError('Invalid publication snapshot declaration')
    relative = Path(manifest['snapshot'])
    path = (root / relative).resolve(strict=True)
    if relative.is_absolute() or '..' in relative.parts or not path.is_relative_to(receipt.parent):
        raise ValueError('Publication snapshot must remain inside its publication directory')
    content = path.read_bytes()
    if _sha(content) != manifest['snapshot_sha256']:
        raise ValueError('Publication snapshot checksum mismatch')
    snapshot = json.loads(gzip.decompress(content) if path.suffix == ".gz" else content)
    current = [cell for cell in cells if cell['cell_type'] == 'code']
    recorded = snapshot['cells']
    expected_steps = [cell['metadata']['field_step'] for cell in current]
    actual_steps = [cell['metadata']['field_step'] for cell in recorded]
    if expected_steps != actual_steps or len(set(actual_steps)) != len(actual_steps):
        raise ValueError('Publication steps differ from the current tutorial')
    code_hashes, output_hashes, phase_counts = {}, {}, {}
    completed = []
    for source, saved in zip(current, recorded):
        step = source['metadata']['field_step']
        code = ''.join(source['source'])
        recorded_code = ''.join(saved['source'])
        if code != publication_code(recorded_code):
            raise ValueError(f'Publication code is stale: {step}')
        code_hashes[step] = _sha(recorded_code.encode())
        outputs, count = saved['outputs'], saved['execution_count']
        if not isinstance(outputs, list) or any(
                not isinstance(output, dict) or output.get('output_type') not in
                ('stream', 'display_data', 'execute_result') for output in outputs):
            raise ValueError(f'Invalid publication output: {step}')
        phase = saved.get('metadata', {}).get('field_execution_phase', 'main')
        if count is None:
            if outputs:
                raise ValueError(f'Unexecuted publication cell has outputs: {step}')
        else:
            if type(count) is not int or count <= phase_counts.get(phase, 0):
                raise ValueError(f'Invalid recorded execution count in phase {phase}: {step}')
            if any(output.get('execution_count') != count for output in outputs
                   if output['output_type'] == 'execute_result'):
                raise ValueError(f'Result count differs from recorded input: {step}')
            phase_counts[phase] = count
            completed.append(step)
        output_hashes[step] = _json_sha(outputs)
    if completed != expected_steps[:len(completed)]:
        raise ValueError('Completed publication cells must form a continuous prefix')
    if (code_hashes != manifest['code_sha256'] or output_hashes != manifest['outputs_sha256']
            or completed != manifest['completed_steps']):
        raise ValueError('Publication content differs from its receipt')
    if (manifest['status'] == 'COMPLETE') != (len(completed) == len(current)):
        raise ValueError('Publication status disagrees with completed steps')
    if manifest['status'] not in ('COMPLETE', 'PARTIAL'):
        raise ValueError('Invalid publication completion status')
    original = manifest['recorded_execution']
    if not isinstance(original.get('notebook_sha256'), str) or len(original['notebook_sha256']) != 64:
        raise ValueError('Publication receipt must retain the original executed-notebook digest')
    for source, saved in zip(current, recorded):
        source['metadata'].update(deepcopy(saved['metadata']))
        source['metadata']['field_publication_snapshot'] = str(receipt.relative_to(root))
        source['execution_count'] = saved['execution_count']
        source['outputs'] = deepcopy(saved['outputs'])
    return dict(loaded=True, kind=manifest['kind'], status=manifest['status'],
                manifest=str(receipt.relative_to(root)), snapshot=str(relative),
                snapshot_sha256=manifest['snapshot_sha256'], code_sha256=code_hashes,
                completed_steps=completed, completed_code_cells=len(completed),
                code_cells=len(current), output_cells=sum(bool(c['outputs']) for c in current),
                recorded_execution=original, model_execution_performed=False,
                raw_archive_included=False, publication_path_aliases=PATH_ALIASES)
