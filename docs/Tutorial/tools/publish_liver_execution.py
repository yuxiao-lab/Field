"""Publish completed liver tutorial cells from a real phased notebook execution."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import tempfile

from sync_tutorial import LIVER_STEPS, liver_cell_metadata, restore_liver_execution


def digest(value):
    return hashlib.sha256(value).hexdigest()


def encoded_json(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()


def publish(root, executed_path, status_path):
    """Snapshot finished cells without relabelling counts or retaining unfinished outputs."""
    root = Path(root).resolve()
    executed_path, status_path = Path(executed_path).resolve(), Path(status_path).resolve()
    record_bytes, status_bytes = executed_path.read_bytes(), status_path.read_bytes()
    record, status = json.loads(record_bytes), json.loads(status_bytes)
    if status.get('field_source_unchanged') is not True:
        raise ValueError('The runner must confirm that the original Field source is unchanged')
    codes = re.findall(r'```python\n(.*?)\n```', (root / 'LIVER_QUICKSTART.md').read_text(), re.S)
    cells = [c for c in record['cells'] if c['cell_type'] == 'code']
    if len(codes) != len(LIVER_STEPS) or [c.get('metadata', {}).get('field_step') for c in cells] != list(LIVER_STEPS):
        raise ValueError('Runner and tutorial must contain the same eight liver steps')
    if [''.join(c['source']) for c in cells] != codes:
        raise ValueError('The executed code does not exactly match the current liver tutorial')
    latest = {row['step']: row for row in status['steps'] if row['step'] in LIVER_STEPS}
    completed = []
    for step in LIVER_STEPS:
        if latest.get(step, {}).get('status') != 'ok':
            break
        completed.append(step)
    if any(latest.get(step, {}).get('status') == 'ok' for step in LIVER_STEPS[len(completed):]):
        raise ValueError('Runner completion records are not a continuous tutorial prefix')
    if any(output.get('output_type') == 'error' for c in cells[:len(completed)]
           for output in c.get('outputs', [])):
        raise ValueError('Completed cells containing error outputs cannot be published')
    complete = len(completed) == len(LIVER_STEPS)
    if complete != (status.get('status') == 'COMPLETE'):
        raise ValueError('Runner status and completed tutorial steps disagree')
    snapshot = deepcopy(record)
    snapshot['cells'] = deepcopy(cells)
    for index, cell in enumerate(snapshot['cells']):
        cell['metadata'].update(liver_cell_metadata(index))
        if LIVER_STEPS[index] not in completed:
            cell['execution_count'], cell['outputs'] = None, []
    notebook_bytes = encoded_json(snapshot)
    notebook_hash = digest(notebook_bytes)
    snapshot_hash = digest(notebook_bytes + record_bytes + status_bytes)
    relative = Path('examples/liver_quickstart/execution') / (
        f'run_{len(completed):02d}_{snapshot_hash[:16]}')
    manifest = dict(
        status='COMPLETE' if complete else 'PARTIAL',
        notebook=str(relative / 'executed.ipynb'), notebook_sha256=notebook_hash,
        completed_steps=completed,
        code_sha256={step: digest(code.encode()) for step, code in zip(LIVER_STEPS, codes)},
        runner_notebook=str(relative / 'runner.ipynb'), runner_notebook_sha256=digest(record_bytes),
        runner_status=str(relative / 'status.json'), runner_status_sha256=digest(status_bytes),
        source_record=str(executed_path), source_status=str(status_path),
        runner_state=status.get('status'), field_source_unchanged=True,
    )
    current = [dict(cell_type='code', metadata=liver_cell_metadata(index),
                    source=code.splitlines(True), execution_count=None, outputs=[])
               for index, code in enumerate(codes)]
    with tempfile.TemporaryDirectory(prefix='field-liver-execution-') as temporary:
        test_root = Path(temporary)
        candidate = test_root / relative
        candidate.mkdir(parents=True)
        (candidate / 'executed.ipynb').write_bytes(notebook_bytes)
        (test_root / relative.parent / 'latest.json').write_bytes(encoded_json(manifest))
        verified = restore_liver_execution(test_root, current)
    # Checkpoint files can be replaced while a long phase runs; retry instead of mixing snapshots.
    if executed_path.read_bytes() != record_bytes or status_path.read_bytes() != status_bytes:
        raise RuntimeError('The runner checkpoint changed during publication; retry the command')
    destination = root / relative
    destination.mkdir(parents=True, exist_ok=True)
    for name, content in [('executed.ipynb', notebook_bytes), ('runner.ipynb', record_bytes),
                          ('status.json', status_bytes)]:
        path = destination / name
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f'Refusing to replace an existing execution snapshot: {path}')
        if not path.exists():
            path.write_bytes(content)
    manifest_path = destination.parent / 'latest.json'
    temporary_manifest = manifest_path.with_suffix('.json.tmp')
    temporary_manifest.write_bytes(encoded_json(manifest))
    temporary_manifest.replace(manifest_path)
    return dict(status=manifest['status'], completed_steps=completed,
                manifest=str(manifest_path), notebook=str(destination / 'executed.ipynb'),
                output_cells=verified['output_cells'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--executed', required=True, type=Path)
    parser.add_argument('--status', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(publish(args.root, args.executed, args.status), indent=2))


if __name__ == '__main__':
    main()
