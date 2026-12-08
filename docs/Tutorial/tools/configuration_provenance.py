"""Verify a configuration-only refresh against its actual execution and original run."""
import hashlib
import json
from pathlib import Path


def validate_configuration_refresh(root, manifest, recorded):
    """Require identical model parameters and unchanged cells outside configuration."""
    if 'configuration_refresh' not in manifest:
        return None

    def local(relative, expected, base=root):
        relative = Path(relative)
        path = (base / relative).resolve(strict=True)
        if relative.is_absolute() or '..' in relative.parts or not path.is_relative_to(base.resolve()):
            raise ValueError('Configuration provenance leaves its resource directory')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Configuration provenance checksum mismatch')
        return path

    path = local(manifest['configuration_refresh'], manifest['configuration_refresh_sha256'])
    receipt = json.loads(path.read_text())
    if receipt['kind'] != 'configuration-only-refresh' or receipt['model_prediction_rerun'] is not False:
        raise ValueError('Invalid configuration refresh declaration')
    original = json.loads(local(receipt['original_notebook'], receipt['original_notebook_sha256']).read_text())
    actual = json.loads(local(receipt['configuration_notebook'], receipt['configuration_notebook_sha256']).read_text())
    old = [c for c in original['cells'] if c['cell_type'] == 'code']
    new = [c for c in recorded if c['cell_type'] == 'code']
    if len(old) != len(new):
        raise ValueError('Configuration refresh changed the number of pipeline cells')
    executed = actual['cells'][receipt['configuration_cell_index']]
    expected_metadata = dict(next(c['metadata'] for c in old
                                 if c['metadata'].get('field_step') == 'configure_prediction'),
                             field_execution_phase=receipt['execution_phase'])
    for previous, current in zip(old, new):
        if previous['metadata'].get('field_step') != 'configure_prediction':
            if previous != current:
                raise ValueError('A cell outside configuration changed during its refresh')
        elif (current['source'] != executed['source'] or current['outputs'] != executed['outputs']
              or current['execution_count'] != executed['execution_count']
              or current['metadata'] != expected_metadata or current['outputs']):
            raise ValueError('The refreshed configuration differs from its actual Notebook execution')
    verification = actual['cells'][receipt['verification_cell_index']]
    text = ''.join(''.join(o['text']) if isinstance(o['text'], list) else o['text']
                   for o in verification['outputs'] if o['output_type'] == 'stream')
    result = json.loads(text)
    if (result.get('status') != 'PASS' or result.get('configuration_equal') is not True
            or result.get('compared_fields') != receipt['compared_fields']
            or result.get('model_prediction_rerun') is not False):
        raise ValueError('The actual old/new configuration comparison did not pass')
    local(receipt['helper'], receipt['helper_sha256'])
    local(receipt['model_metadata'], receipt['model_metadata_sha256'], root.parents[1])
    return receipt
