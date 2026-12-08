"""Independent source preparation uses shared QC and preserves source values."""
import json
from pathlib import Path
import anndata as ad
import numpy as np
import pytest
from field.inference.preparation import prepare_source


def test_source_preparation_matches_qc_and_preserves_coordinates(tmp_path):
    source = ad.AnnData(np.array([[3, 0, 1], [0, 0, 0], [0, 2, 4]], dtype=np.float32))
    source.layers['count'] = source.X.copy()
    source.obsm['spatial'] = np.array([[2., 3.], [5., 1.], [9., 8.]])
    source.obs['annotation'] = ['Liver', 'Other', 'Liver']
    raw = tmp_path / 'raw.h5ad'
    source.write_h5ad(raw)
    paths = prepare_source(raw, tmp_path / 'prepared', min_genes=1, min_cells=1)
    result = ad.read_h5ad(paths['source_h5ad'])
    assert result.obs_names.tolist() == source.obs_names[[0, 2]].tolist()
    np.testing.assert_array_equal(result.X, source.X[[0, 2]])
    np.testing.assert_array_equal(result.layers['count'], source.layers['count'][[0, 2]])
    np.testing.assert_array_equal(result.obsm['spatial'], source.obsm['spatial'][[0, 2]])
    info = result.uns['independent_test_preparation']
    assert not any(info[key] for key in ('other_section_used_for_selection', 'paired_ICPC_used', 'paired_label1_used'))
    assert json.loads((tmp_path / 'prepared/PREPARATION.json').read_text())['status'] == 'COMPLETE'
    with pytest.raises(FileExistsError):
        prepare_source(raw, tmp_path / 'prepared', min_genes=1, min_cells=1)


@pytest.mark.parametrize('key', ['roi', 'encoder'])
def test_bad_keyword_mapping_does_not_create_output(tmp_path, key):
    output = tmp_path / 'bad'
    with pytest.raises(ValueError, match='mapping'):
        prepare_source(tmp_path / 'raw.h5ad', output, **{key: ['not a mapping']})
    assert not output.exists()
