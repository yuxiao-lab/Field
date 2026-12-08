import copy
import json
from pathlib import Path

import numpy as np
import pytest

from field.evaluation import score_nine_metrics, FrozenReferenceConfig, load_frozen_reference, evaluate_prediction
from field.evaluation import _engine, _metrics
from field.common.io import sha256

ROOT = Path(__file__).resolve().parents[1]


def score_fixture():
    return json.loads((ROOT / 'tests/fixtures/evaluation_synthetic.json').read_text())


def test_synthetic_score_matches_hand_calculated_result():
    f = score_fixture()
    result = score_nine_metrics(f['raw'], f['floor'], f['ceiling'],
                               n_prediction=f['n_prediction'], n_target=f['n_target'])
    expected = copy.deepcopy(f['expected'])
    aliases = {'MMD': 'MMDS', 'SDD': 'SDDS', 'TSR': 'TSRS'}
    expected['scores'] = {aliases.get(k, k): v for k, v in expected['scores'].items()}
    expected['group442_total_score'] = pytest.approx(expected['group442_total_score'], abs=1e-12)
    assert result == expected
    assert set(result['scores']) == {'DES', 'DCS', 'MMDS', 'CSS', 'SDDS', 'ODS', 'TSRS', 'NFS'}
    assert result['metric_count'] == 9
    assert result['group442_total_score'] == pytest.approx(58.5, abs=1e-12)


def test_invalid_calibration_is_rejected():
    f = score_fixture()
    with pytest.raises(ValueError, match='Invalid frozen reference'):
        score_nine_metrics(f['raw'], f['floor'], f['floor'],
                           n_prediction=f['n_prediction'], n_target=f['n_target'])


def test_small_h5ad_frozen_evaluation_and_sampling_identity(tmp_path):
    import anndata as ad
    from scipy import sparse
    from scipy.spatial.distance import cdist
    rng = np.random.default_rng(52)
    n, g = 80, 12
    source = rng.gamma(2, 1, (n, g)).astype(np.float32)
    target = rng.gamma(2, 1, (n, g)).astype(np.float32)
    target[:, :4] += 2
    xy = rng.normal(size=(n, 2)).astype(np.float32)
    genes = np.asarray([f'g{i}' for i in range(g)])
    left = np.arange(g)
    right = np.roll(left, 1)
    anchor = _engine.anchor(_metrics, target, xy, 42, (left, right))
    up, down = _engine.truth_stats(_metrics, target, source)
    pc = ((target - anchor['pca_mean']) @ anchor['pca_components'].T).astype(np.float32)
    nb = _engine.nb(pc, xy, anchor['nfs_centers'])
    distances = cdist(nb, nb, 'sqeuclidean')
    gamma = 1 / np.median(distances[np.triu_indices(len(nb), 1)])
    na = dict(pca_mean=anchor['pca_mean'], pca_components=anchor['pca_components'],
              target_nb=nb, gamma=gamma, anchor_seed=42)
    truth, nfs = tmp_path / 'truth', tmp_path / 'nfs'
    truth.mkdir(); nfs.mkdir()
    # Fixture calibration is explicit and fixed, never fitted on the prediction.
    f = score_fixture()
    (truth / 'reference.json').write_text(json.dumps(dict(pair_key='toy', floor=f['floor'], ceiling=f['ceiling'])))
    (nfs / 'reference.json').write_text(json.dumps(dict(pair_key='toy', floor={'NFS': f['floor']['neighborhood_mmd']}, ceiling={'NFS': f['ceiling']['neighborhood_mmd']})))
    np.savez(truth / 'truth_samples.npz', genes=genes, source_x=source, target_x=target, target_xy=xy)
    np.savez(truth / 'truth_DEG.npz', up=up, down=down)
    np.savez(truth / 'main_anchor.npz', **anchor)
    np.savez(nfs / 'anchor.npz', **na)
    config = FrozenReferenceConfig('toy', str(truth), str(nfs), n, n,
        sha256(truth / 'reference.json'), sha256(nfs / 'reference.json'), 'toy-fixed', 'complete toy population')
    ref = load_frozen_reference(config)
    a = ad.AnnData(sparse.csr_matrix(target)); a.var_names = genes
    a.obsm['spatial'] = xy
    prediction = tmp_path / 'prediction.h5ad'; a.write_h5ad(prediction)
    result = evaluate_prediction(prediction, ref, output_json=tmp_path / 'score.json')
    again = evaluate_prediction(prediction, ref, sampling_npz=tmp_path / 'score.sampling.npz')
    assert result == again
    assert result['cell_number_skill'] == 1
    assert result['scores']['ODS'] == 1
    assert result['scores']['TSRS'] == 1
    assert result['prediction_used_for_reference_fitting'] is False
    np.savez(tmp_path / 'wrong.npz', rows=np.arange(n), cell_ids=np.repeat('wrong', n))
    with pytest.raises(ValueError, match='cell IDs'):
        evaluate_prediction(prediction, ref, sampling_npz=tmp_path / 'wrong.npz')


def test_frozen_reference_rejects_wrong_hash(tmp_path):
    (tmp_path / 'reference.json').write_text('{}')
    config = FrozenReferenceConfig('p', str(tmp_path), str(tmp_path), 10, 20,
                                   'wrong', 'wrong', 'seed', 'complete')
    with pytest.raises(ValueError, match='hash mismatch'):
        load_frozen_reference(config)
