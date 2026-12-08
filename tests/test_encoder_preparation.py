import numpy as np
import pytest
from scipy import sparse
from field.encoder import align_human_counts, fit_technology_mean, validate_technology_mean

def test_human_duplicate_mapping_sums_before_gene_qc():
    x = sparse.csr_matrix([[2, 3, 0, 9], [0, 1, 4, 2]], dtype=np.float32)
    mapping = [{'gene': gene, 'token_id': token} for gene, token in zip(['A', 'AliasA', 'B', 'unmapped'], [30, 30, 31, -1])]
    aligned = align_human_counts(x, ['A', 'AliasA', 'B', 'unmapped'], mapping, min_cells=1)
    assert aligned.shape == (2, 20310)
    np.testing.assert_array_equal(aligned[:, :2].toarray(), [[5, 0], [1, 4]])
    qc = align_human_counts(x, ['A', 'AliasA', 'B', 'unmapped'], mapping, min_cells=2)
    np.testing.assert_array_equal(qc[:, :2].toarray(), [[5, 0], [1, 0]])
    with pytest.raises(ValueError, match='no encoder genes'):
        align_human_counts(x, ['A', 'AliasA', 'B', 'unmapped'], mapping, min_cells=3)

def test_train_mean_matches_original_detected_cell_math_and_rejects_leakage():
    x = sparse.csr_matrix(([1., 3., 2.], ([0, 0, 1], [0, 1, 0])), shape=(2, 20310))
    mean, meta = fit_technology_mean([('train_A', x)], section_splits={'train_A': 'train'}, block_size=1)
    assert mean[0] == 6250 and mean[1] == 7500
    assert np.count_nonzero(mean) == 2
    checked, checked_meta = validate_technology_mean(mean, meta)
    np.testing.assert_array_equal(checked, mean)
    assert checked_meta['fit_sample_ids'] == ['train_A']
    with pytest.raises(ValueError, match='train-only'):
        fit_technology_mean([('test_A', x)], section_splits={'test_A': 'test'})
    with pytest.raises(ValueError, match='exactly once'):
        fit_technology_mean([('train_A', x), ('train_A', x)], section_splits={'train_A': 'train'})
    changed = mean.copy()
    changed[0] += 1
    with pytest.raises(ValueError, match='hash'):
        validate_technology_mean(changed, meta)
    with pytest.raises(ValueError, match='provenance'):
        validate_technology_mean(mean, None)

def test_raw_counts_and_mapping_integrity():
    mapping = [{'gene': 'A', 'token_id': 30}]
    with pytest.raises(ValueError, match='integer'):
        align_human_counts(np.array([[1.2]]), ['A'], mapping, min_cells=1)
    with pytest.raises(ValueError, match='every source gene'):
        align_human_counts(np.array([[1]]), ['B'], mapping, min_cells=1)
    with pytest.raises(ValueError, match='Invalid Nicheformer'):
        align_human_counts(np.array([[1]]), ['A'], [{'gene': 'A', 'token_id': 10}], min_cells=1)
