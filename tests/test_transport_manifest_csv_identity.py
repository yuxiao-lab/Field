"""Preserve checksum strings without native CSV numeric-inference failures."""
import subprocess
import sys

from test_training_entrypoints import prepared


CHECKSUM = '666e63408651741f3a61ed2b4a885b52ccff0ed88b618c54139d522f631581cc'


def _run(code, *args):
    result = subprocess.run([sys.executable, '-c', code, *map(str, args)],
                            text=True, capture_output=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


def test_unit_reader_preserves_exponent_like_checksum_and_empty_fields(tmp_path):
    path = tmp_path / 'unit.csv'
    path.write_text('unit_id,n_T1,T2_cell_ids_sha256,cluster_id\nu,25,' + CHECKSUM + ',\n')
    _run('''
import sys
from field.data_preprocessing.flow_manifest import _frame
row = _frame(sys.argv[1]).iloc[0]
assert row.T2_cell_ids_sha256 == sys.argv[2]
assert row.cluster_id == ''
assert int(row.n_T1) == 25
''', path, CHECKSUM)


def test_training_reader_preserves_checksum_and_numeric_semantics(tmp_path):
    root, _, _, _, table = prepared(tmp_path)
    table['T2_cell_ids_sha256'] = CHECKSUM
    table.to_csv(root / 'fm_input_manifest.csv', index=False)
    _run('''
import sys
from field.training.dataset import CachedFlowDataset
dataset = CachedFlowDataset(sys.argv[1], ['train'], stage_order=['E9.5', 'E10.5'])
assert dataset.manifest.iloc[0].T2_cell_ids_sha256 == sys.argv[2]
assert dataset.num_units == 1
assert dataset.unit_pair_count(0) == 8
assert dataset.total_pairs == 8
''', root, CHECKSUM)
