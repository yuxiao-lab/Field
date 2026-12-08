"""Decoder entrypoint safety and unchanged CPU training behavior."""
from dataclasses import replace
import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import sparse

from field.models import ResidualWideDecoder
from field.training import decoder
from field.training.decoder import DecoderTrainingConfig, train_decoder
from field.training.decoder_math import ResidentSplit
from field.training.reader import LazyArray


@pytest.fixture
def prepared(tmp_path):
    rng = np.random.default_rng(19)
    genes = np.array([f'g{i}' for i in range(6)])
    panel, stats = tmp_path/'genes.npy', tmp_path/'stats.npz'
    np.save(panel, genes)
    np.savez(stats, genes=genes, mean=np.full(6, .2), std=np.full(6, .7))
    def split(label, n):
        return ResidentSplit(rng.normal(size=(n, 4)).astype(np.float16),
                             rng.random((n, 6)).astype(np.float16),
                             [dict(sample_id=label, start=0, stop=n, n_cells=n)],
                             [torch.tensor([True, True, False, True, True, True])])
    train, val = split('train-section', 13), split('val-section', 7)
    cfg = DecoderTrainingConfig(epochs=3, device='cpu', amp_dtype='none', input_dim=4,
                                width=8, expansion=16, n_blocks=1, cells_per_slice=4,
                                slices_per_batch=2, workers=2, subchunk_rows=2,
                                checkpoint_every=1, torch_threads=1)
    return cfg, dict(gene_panel=panel, statistics_path=stats, train_split=train, val_split=val)


def snapshot(path):
    return {str(p.relative_to(path)): p.read_bytes() for p in path.rglob('*') if p.is_file()}


def reject_runtime(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Input and output checks must precede RNG, model and CUDA initialization')
    monkeypatch.setattr(decoder, 'seed_all', forbidden)
    monkeypatch.setattr(decoder, 'ResidualWideDecoder', forbidden)
    monkeypatch.setattr(torch.cuda, 'is_available', forbidden)


@pytest.mark.parametrize('setting,value', [
    ('epochs', 0), ('epochs', 1.5), ('input_dim', True), ('width', 0),
    ('expansion', -1), ('n_blocks', -1), ('cells_per_slice', 0),
    ('slices_per_batch', 1.1), ('workers', 0), ('torch_threads', False),
    ('checkpoint_every', 0), ('subchunk_rows', .5), ('seed', -1), ('seed', 2**32),
    ('learning_rate', 0), ('learning_rate', '1e-4'), ('learning_rate', np.nan),
    ('weight_decay', -1), ('weight_decay', np.inf), ('resume', 'false'),
    ('loss_weights', (1., .1)), ('loss_weights', (1., .1, -.1, .05)),
    ('loss_weights', (1., .1, np.nan, .05)), ('loss_weights', (0., 0., 0., 0.)),
    ('amp_dtype', 'float32'), ('initialization', 'pretrained'), ('device', 'invalid'),
    ('device', 'meta'),
])
def test_invalid_config(setting, value):
    with pytest.raises(ValueError):
        DecoderTrainingConfig(**{setting: value})


@pytest.mark.parametrize('change', [
    'mean_matrix', 'std_short', 'std_zero', 'std_negative', 'std_nan',
    'mean_inf', 'mean_half_overflow', 'std_half_overflow', 'std_half_zero',
    'gene_reorder', 'gene_duplicate', 'gene_matrix', 'gene_blank', 'gene_empty',
])
def test_bad_statistics_fail_before_runtime_without_outputs(prepared, tmp_path, monkeypatch, change):
    cfg, kwargs = prepared
    with np.load(kwargs['statistics_path']) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    if change == 'mean_matrix': arrays['mean'] = arrays['mean'][None]
    elif change == 'std_short': arrays['std'] = arrays['std'][:-1]
    elif change == 'std_zero': arrays['std'][0] = 0
    elif change == 'std_negative': arrays['std'][0] = -1
    elif change == 'std_nan': arrays['std'][0] = np.nan
    elif change == 'mean_inf': arrays['mean'][0] = np.inf
    elif change == 'mean_half_overflow': arrays['mean'][0] = 70000
    elif change == 'std_half_overflow': arrays['std'][0] = 70000
    elif change == 'std_half_zero': arrays['std'][0] = 1e-10
    elif change == 'gene_reorder': arrays['genes'] = arrays['genes'][::-1]
    else:
        genes = arrays['genes'].copy()
        if change == 'gene_duplicate': genes[0] = genes[1]
        elif change == 'gene_matrix': genes = genes[None]
        elif change == 'gene_blank': genes[0] = ''
        elif change == 'gene_empty': genes = genes[:0]
        np.save(kwargs['gene_panel'], genes)
    np.savez(kwargs['statistics_path'], **arrays)
    reject_runtime(monkeypatch)
    output = tmp_path/'run'
    with pytest.raises(ValueError):
        train_decoder(tmp_path, output, cfg, **kwargs)
    assert not output.exists()


@pytest.mark.parametrize('change', [
    'embedding_width', 'expression_width', 'cell_mismatch', 'dtype', 'nan',
    'range_gap', 'range_overlap', 'range_short', 'range_fraction', 'n_cells',
    'mask_empty', 'mask_type', 'mask_shape', 'mask_count', 'sample_duplicate',
])
def test_bad_split_rejected_before_runtime(prepared, tmp_path, monkeypatch, change):
    cfg, kwargs = prepared
    split = kwargs['train_split']
    if change == 'embedding_width': split.embedding = split.embedding[:, :-1]
    elif change == 'expression_width': split.expression = split.expression[:, :-1]
    elif change == 'cell_mismatch': split.expression = split.expression[:-1]
    elif change == 'dtype': split.embedding = split.embedding.astype(np.float32)
    elif change == 'nan': split.expression[0, 0] = np.nan
    elif change == 'range_gap': split.ranges[0]['start'] = 1
    elif change == 'range_overlap':
        split.ranges.append(dict(start=12, stop=13)); split.measured_masks *= 2
    elif change == 'range_short': split.ranges[0].update(stop=12, n_cells=12)
    elif change == 'range_fraction': split.ranges[0]['stop'] = 13.0
    elif change == 'n_cells': split.ranges[0]['n_cells'] = 12
    elif change == 'mask_empty': split.measured_masks[0] = torch.zeros(6, dtype=torch.bool)
    elif change == 'mask_type': split.measured_masks[0] = torch.ones(6)
    elif change == 'mask_shape': split.measured_masks[0] = torch.ones(5, dtype=torch.bool)
    elif change == 'mask_count': split.measured_masks = []
    elif change == 'sample_duplicate':
        split.ranges = [dict(sample_id='same', start=0, stop=6), dict(sample_id='same', start=6, stop=13)]
        split.measured_masks *= 2
    reject_runtime(monkeypatch)
    with pytest.raises(ValueError):
        train_decoder(tmp_path, tmp_path/'run', cfg, **kwargs)
    assert not (tmp_path/'run').exists()


@pytest.mark.parametrize('change', ['same_section', 'same_split', 'shared_rows', 'val_without_train'])
def test_validation_leakage_or_discard_rejected(prepared, tmp_path, monkeypatch, change):
    cfg, kwargs = prepared
    if change == 'same_section': kwargs['val_split'].ranges[0]['sample_id'] = 'train-section'
    elif change == 'same_split': kwargs['val_split'] = kwargs['train_split']
    elif change == 'shared_rows': kwargs['val_split'].embedding = kwargs['train_split'].embedding[:7]
    else: kwargs['train_split'] = None
    reject_runtime(monkeypatch)
    with pytest.raises(ValueError):
        train_decoder(tmp_path, tmp_path/'run', cfg, **kwargs)
    assert not (tmp_path/'run').exists()


@pytest.mark.parametrize('split_label', ['train', 'val', 'test'])
def test_manifest_section_duplicates_precede_reader(prepared, tmp_path, monkeypatch, split_label):
    cfg, kwargs = prepared
    kwargs.update(train_split=None, val_split=None)
    (tmp_path/'sections.json').write_text(json.dumps([
        dict(section='same', split='train'), dict(section='same', split=split_label)]))
    reject_runtime(monkeypatch)
    monkeypatch.setattr(decoder, 'PreloadedSectionReader', lambda *a: pytest.fail('Reader must not preload leaked sections'))
    with pytest.raises(ValueError, match='unique'):
        train_decoder(tmp_path, tmp_path/'run', cfg, **kwargs)


@pytest.mark.parametrize('change', ['values', 'order', 'mask', 'config', 'statistics', 'no_resume'])
def test_incompatible_output_fails_before_seed_model_or_cuda(prepared, tmp_path, monkeypatch, change):
    cfg, kwargs = prepared
    cfg = replace(cfg, epochs=1)
    output = tmp_path/'run'
    train_decoder(tmp_path, output, cfg, **kwargs)
    original = snapshot(output)
    if change == 'values': kwargs['train_split'].embedding[0, 0] += np.float16(.1)
    elif change == 'order': kwargs['train_split'].embedding = kwargs['train_split'].embedding[::-1].copy()
    elif change == 'mask': kwargs['train_split'].measured_masks[0][2] = True
    elif change == 'config': cfg = replace(cfg, learning_rate=2e-4)
    elif change == 'statistics':
        np.savez(kwargs['statistics_path'], genes=np.load(kwargs['gene_panel']), mean=np.full(6, .3), std=np.full(6, .7))
    else: cfg = replace(cfg, resume=False)
    reject_runtime(monkeypatch)
    with pytest.raises((ValueError, FileExistsError)):
        train_decoder(tmp_path, output, cfg, **kwargs)
    assert snapshot(output) == original


def _assert_state_equal(a, b):
    if isinstance(a, torch.Tensor): torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a: _assert_state_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b): _assert_state_equal(x, y)
    else: assert a == b


@pytest.mark.parametrize('validation', [False, True])
@pytest.mark.parametrize('initialization', ['scratch', 'mouse_pretrained'])
def test_actual_cpu_interruption_resume_is_exact(prepared, tmp_path, monkeypatch, validation, initialization):
    cfg, kwargs = prepared
    cfg = replace(cfg, initialization=initialization)
    if not validation: kwargs['val_split'] = None
    if initialization == 'mouse_pretrained':
        source = ResidualWideDecoder(4, 9, 8, 16, 1)
        kwargs['pretrained_checkpoint'] = tmp_path/'mouse.pt'
        torch.save(dict(model_state_dict=source.state_dict()), kwargs['pretrained_checkpoint'])
    run_epoch = decoder.core.run_epoch
    def interrupted(*args, **kw):
        if args[7] == 2: raise RuntimeError('simulated epoch interruption')
        return run_epoch(*args, **kw)
    monkeypatch.setattr(decoder.core, 'run_epoch', interrupted)
    with pytest.raises(RuntimeError, match='simulated'):
        train_decoder(tmp_path, tmp_path/'resumed', cfg, **kwargs)
    monkeypatch.setattr(decoder.core, 'run_epoch', run_epoch)
    resumed = train_decoder(tmp_path, tmp_path/'resumed', cfg, **kwargs)
    baseline = train_decoder(tmp_path, tmp_path/'baseline', cfg, **kwargs)
    for name in ['model_state_dict', 'optimizer', 'scheduler']:
        a = torch.load(tmp_path/'resumed/resume_full_model_optimizer.pt', map_location='cpu', weights_only=False)[name]
        b = torch.load(tmp_path/'baseline/resume_full_model_optimizer.pt', map_location='cpu', weights_only=False)[name]
        _assert_state_equal(a, b)
    assert resumed['best_epoch'] == baseline['best_epoch']
    assert resumed['final_body_sha256'] == baseline['final_body_sha256']
    if initialization == 'mouse_pretrained':
        assert resumed['initial_body_sha256'] == resumed['final_body_sha256']
    else:
        assert resumed['initial_body_sha256'] != resumed['final_body_sha256']
    original = snapshot(tmp_path/'resumed')
    again = train_decoder(tmp_path, tmp_path/'resumed', cfg, **kwargs)
    assert again == resumed
    assert snapshot(tmp_path/'resumed') == original


@pytest.mark.parametrize('change', ['missing', 'signature', 'epoch', 'history', 'scheduler', 'nan_weight'])
def test_invalid_resume_does_not_overwrite(prepared, tmp_path, monkeypatch, change):
    cfg, kwargs = prepared
    cfg = replace(cfg, epochs=1)
    output = tmp_path/'run'
    train_decoder(tmp_path, output, cfg, **kwargs)
    checkpoint = output/'resume_full_model_optimizer.pt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if change == 'missing': checkpoint.unlink()
    else:
        if change == 'signature': saved['signature'] = 'wrong'
        elif change == 'epoch': saved['epoch'] = 2
        elif change == 'history': saved['history'] = []
        elif change == 'scheduler': saved['scheduler'] = None
        elif change == 'nan_weight': next(iter(saved['model_state_dict'].values())).fill_(np.nan)
        torch.save(saved, checkpoint)
    original = snapshot(output)
    reject_runtime(monkeypatch)
    with pytest.raises(ValueError):
        train_decoder(tmp_path, output, cfg, **kwargs)
    assert snapshot(output) == original


def test_fixed_schedule_and_prespecified_checkpoint_epochs(prepared, tmp_path, monkeypatch):
    cfg, kwargs = prepared
    cfg = replace(cfg, epochs=100, checkpoint_every=100)
    kwargs['val_split'] = None
    def epoch(*args, **kw): return np.array([1., 2., 3., 4., 5.]), 0., 1, len(args[1].expression)
    monkeypatch.setattr(decoder.core, 'run_epoch', epoch)
    result = train_decoder(tmp_path, tmp_path/'run', cfg, **kwargs)
    log = pd.read_csv(tmp_path/'run/decoder_train_log.csv').set_index('epoch')
    assert list(log.loc[[1, 79, 80, 94, 95, 100], 'learning_rate_used']) == [1e-4, 1e-4, 3e-5, 3e-5, 9e-6, 9e-6]
    assert (tmp_path/'run/decoder_epoch_085.pt').exists()
    assert (tmp_path/'run/decoder_epoch_100.pt').exists()
    assert result['best_epoch'] is None


def test_validation_selects_minimum_cell_huber(prepared, tmp_path, monkeypatch):
    cfg, kwargs = prepared
    def epoch(*args, **kw):
        losses = np.array([0., [3., 1., 2.][args[7]-1], 0., 0., 0.])
        return losses, 0., 1, len(args[1].expression)
    monkeypatch.setattr(decoder.core, 'run_epoch', epoch)
    result = train_decoder(tmp_path, tmp_path/'run', cfg, **kwargs)
    saved = torch.load(tmp_path/'run/best_decoder_checkpoint.pt', map_location='cpu', weights_only=False)
    assert result['best_epoch'] == saved['epoch'] == 2


def test_frozen_body_corruption_is_rejected_before_output(prepared, tmp_path):
    cfg, kwargs = prepared
    cfg = replace(cfg, epochs=1, initialization='mouse_pretrained')
    checkpoint = tmp_path/'mouse.pt'
    torch.save(dict(model_state_dict=ResidualWideDecoder(4, 9, 8, 16, 1).state_dict()), checkpoint)
    kwargs['pretrained_checkpoint'] = checkpoint
    output = tmp_path/'run'
    train_decoder(tmp_path, output, cfg, **kwargs)
    path = output/'resume_full_model_optimizer.pt'
    saved = torch.load(path, map_location='cpu', weights_only=False)
    saved['model_state_dict']['input_norm.weight'][0] += 1
    torch.save(saved, path)
    before = snapshot(output)
    with pytest.raises(ValueError, match='frozen body'):
        train_decoder(tmp_path, output, cfg, **kwargs)
    assert snapshot(output) == before


@pytest.mark.parametrize('change', ['architecture', 'nonfinite', 'missing_state'])
def test_transfer_validation_preserves_model_on_failure(tmp_path, change):
    model = ResidualWideDecoder(4, 6, 8, 16, 1)
    initial = copy.deepcopy(model.state_dict())
    source = ResidualWideDecoder(4, 9, 9 if change == 'architecture' else 8, 16, 1)
    payload = dict(model_state_dict=source.state_dict())
    if change == 'nonfinite': payload['model_state_dict']['input_norm.weight'][0] = np.nan
    if change == 'missing_state': payload = {}
    path = tmp_path/'source.pt'
    torch.save(payload, path)
    with pytest.raises(ValueError):
        decoder.initialize_decoder(model, 'mouse_pretrained', path)
    _assert_state_equal(model.state_dict(), initial)


@pytest.mark.parametrize('resume', [False, True])
def test_orphan_checkpoint_is_not_overwritten(prepared, tmp_path, monkeypatch, resume):
    cfg, kwargs = prepared
    cfg = replace(cfg, epochs=1, resume=resume)
    output = tmp_path/'run'
    output.mkdir()
    (output/'decoder_epoch_001.pt').write_bytes(b'keep')
    reject_runtime(monkeypatch)
    with pytest.raises((ValueError, FileExistsError)):
        train_decoder(tmp_path, output, cfg, **kwargs)
    assert snapshot(output) == {'decoder_epoch_001.pt': b'keep'}


def lazy_split(tmp_path):
    rng = np.random.default_rng(16)
    genes = np.array([f'g{i}' for i in range(6)])
    directory = tmp_path/'cache'
    directory.mkdir()
    (directory/'COMPLETE.json').write_text('{"bitwise_verified": true}')
    data = dict(embedding=rng.normal(size=(13, 512)).astype(np.float32),
                counts=sparse.csr_matrix(rng.poisson(3, size=(13, 5)).astype(np.float32)),
                columns=np.array([0, 1, -1, 2, 3, 4]), library_size=np.full(13, 100., dtype=np.float32))
    class Reader:
        def get(self, section): return data
        def paths(self, section): return (directory,)
    reader = Reader()
    reader.genes = genes
    rows = [dict(section='lazy-section', start=0, stop=13, indices=np.arange(13))]
    split = ResidentSplit(LazyArray(rows, reader, 'embedding'), LazyArray(rows, reader, 'expression'),
                          [dict(sample_id='lazy-section', start=0, stop=13, n_cells=13)],
                          [torch.from_numpy(data['columns'] >= 0)])
    return split, data


@pytest.mark.parametrize('change', [
    'library_zero', 'library_nan', 'library_shape', 'library_string', 'negative_counts',
    'nan_counts', 'count_float32_overflow', 'normalization_overflow', 'embedding_nan',
    'embedding_half_overflow', 'indices_duplicate', 'indices_negative', 'indices_outside',
    'indices_disagree', 'mask_disagree', 'columns_outside', 'columns_duplicate', 'row_disagree',
])
def test_lazy_inputs_fail_before_runtime_without_dense_expression(prepared, tmp_path, monkeypatch, change):
    cfg, kwargs = prepared
    cfg = replace(cfg, input_dim=512)
    split, data = lazy_split(tmp_path)
    kwargs.update(train_split=split, val_split=None)
    if change == 'library_zero': data['library_size'][0] = 0
    elif change == 'library_nan': data['library_size'][0] = np.nan
    elif change == 'library_shape': data['library_size'] = data['library_size'][:, None]
    elif change == 'library_string': data['library_size'] = data['library_size'].astype(str)
    elif change == 'negative_counts': data['counts'].data[0] = -1
    elif change == 'nan_counts': data['counts'].data[0] = np.nan
    elif change == 'count_float32_overflow':
        data['counts'] = data['counts'].astype(np.float64)
        data['counts'].data[0] = 1e40
    elif change == 'normalization_overflow':
        data['library_size'] = data['library_size'].astype(np.float64)
        data['library_size'][0] = 1e-100
    elif change == 'embedding_nan': data['embedding'][0, 0] = np.nan
    elif change == 'embedding_half_overflow': data['embedding'][0, 0] = 70000
    elif change == 'indices_duplicate': split.expression.rows[0]['indices'][0] = 1
    elif change == 'indices_negative': split.expression.rows[0]['indices'][0] = -1
    elif change == 'indices_outside': split.expression.rows[0]['indices'][-1] = 13
    elif change == 'indices_disagree':
        split.embedding.rows = copy.deepcopy(split.embedding.rows)
        split.embedding.rows[0]['indices'] = np.arange(13)[::-1]
    elif change == 'mask_disagree': split.measured_masks[0][2] = True
    elif change == 'columns_outside': data['columns'][0] = 5
    elif change == 'columns_duplicate': data['columns'][0] = 1
    elif change == 'row_disagree': split.expression.rows[0]['stop'] = 12
    monkeypatch.setattr(LazyArray, '__getitem__', lambda *args: pytest.fail('Preflight must not materialize dense expression'))
    reject_runtime(monkeypatch)
    with pytest.raises(ValueError):
        train_decoder(tmp_path, tmp_path/'run', cfg, **kwargs)
    assert not (tmp_path/'run').exists()


def test_lazy_and_resident_training_have_identical_weights(prepared, tmp_path):
    cfg, kwargs = prepared
    cfg = replace(cfg, epochs=1, input_dim=512)
    split, _ = lazy_split(tmp_path)
    resident = ResidentSplit(split.embedding[:], split.expression[:], copy.deepcopy(split.ranges), split.measured_masks)
    kwargs.update(train_split=split, val_split=None)
    lazy = train_decoder(tmp_path, tmp_path/'lazy', cfg, **kwargs)
    kwargs['train_split'] = resident
    dense = train_decoder(tmp_path, tmp_path/'dense', cfg, **kwargs)
    a = torch.load(lazy['last_checkpoint'], weights_only=False, map_location='cpu')
    b = torch.load(dense['last_checkpoint'], weights_only=False, map_location='cpu')
    _assert_state_equal(a['model_state_dict'], b['model_state_dict'])
