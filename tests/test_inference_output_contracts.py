from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import hashlib
import json
from pathlib import Path
import zipfile

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from field.inference import bundle, calibration
from field.inference.calibration_core import calibrate_exact_duplicates


def weight_files(tmp_path):
    paths = [tmp_path / 'flow.pt', tmp_path / 'decoder.pt']
    for path, content in zip(paths, (b'unchanged flow bytes', b'unchanged complete decoder bytes')):
        path.write_bytes(content)
    return paths


def test_bundle_preserves_bytes_and_uses_exclusive_temporary_files(tmp_path, monkeypatch):
    paths = weight_files(tmp_path)
    target = tmp_path / 'model.pt'
    barrier, link = Barrier(2), bundle.os.link
    def together(source, destination):
        if Path(destination) == target:
            barrier.wait(timeout=5)
        return link(source, destination)
    monkeypatch.setattr(bundle.os, 'link', together)
    def create():
        try:
            return bundle.create_model_file(*paths, target)
        except FileExistsError:
            return None
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: create(), range(2)))
    assert sum(result == target for result in results) == 1
    with bundle.FieldModel.load(target)._extracted() as extracted:
        assert extracted['flow'].read_bytes() == paths[0].read_bytes()
        assert extracted['decoder'].read_bytes() == paths[1].read_bytes()
    assert not list(tmp_path.glob('.model.pt.*.tmp'))


def test_source_change_during_bundle_copy_is_not_published(tmp_path, monkeypatch):
    paths = weight_files(tmp_path)
    target, original = tmp_path / 'model.pt', zipfile.ZipFile.open
    def change_source(self, name, mode='r', *args, **kwargs):
        result = original(self, name, mode, *args, **kwargs)
        if name == 'weights/flow.pt' and mode == 'w':
            paths[0].write_bytes(b'changed while copying')
        return result
    monkeypatch.setattr(zipfile.ZipFile, 'open', change_source)
    with pytest.raises(ValueError, match='changed while'):
        bundle.create_model_file(*paths, target)
    assert not target.exists() and not list(tmp_path.glob('.model.pt.*.tmp'))


@pytest.mark.parametrize('case', ['record_type', 'hash_type', 'members_type', 'duplicate_flow', 'duplicate_manifest'])
def test_bundle_manifest_rejects_ambiguous_or_malformed_members(tmp_path, case):
    manifest = dict(format='field.model.v2', decoder_mode='full_no_affine', members={
        name: dict(path=f'weights/{name}.pt', sha256=hashlib.sha256(name.encode()).hexdigest())
        for name in ('flow', 'decoder')})
    if case == 'record_type': manifest['members']['flow'] = None
    elif case == 'hash_type': manifest['members']['flow']['sha256'] = 3
    elif case == 'members_type': manifest['members'] = ['flow', 'decoder']
    target = tmp_path / 'model.pt'
    with zipfile.ZipFile(target, 'w') as archive:
        archive.writestr('manifest.json', json.dumps(manifest))
        for name in ('flow', 'decoder'):
            archive.writestr(f'weights/{name}.pt', name)
        if case.startswith('duplicate'):
            with pytest.warns(UserWarning):
                archive.writestr('manifest.json' if case == 'duplicate_manifest' else 'weights/flow.pt', 'duplicate')
    with pytest.raises(ValueError):
        bundle.FieldModel.load(target)


def test_bundle_corruption_is_rejected_before_any_component_load(tmp_path):
    manifest = dict(format='field.model.v2', decoder_mode='full_no_affine', members={
        name: dict(path=f'weights/{name}.pt', sha256='0' * 64) for name in ('flow', 'decoder')})
    target = tmp_path / 'model.pt'
    with zipfile.ZipFile(target, 'w') as archive:
        archive.writestr('manifest.json', json.dumps(manifest))
        archive.writestr('weights/flow.pt', b'bad')
        archive.writestr('weights/decoder.pt', b'bad')
    with pytest.raises(ValueError, match='checksum'):
        with bundle.FieldModel.load(target).components():
            pytest.fail('Corrupted weights reached model loading')


def prediction():
    value = ad.AnnData(np.arange(20, dtype=np.float32).reshape(5, 4),
        obs=pd.DataFrame(index=[f'c{i}' for i in range(5)]), var=pd.DataFrame(index=list('abcd')))
    value.obsm['spatial'] = np.array([[0., 0.], [0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    value.obs['growth_weight'] = np.arange(5, dtype=np.float32)
    return value


def test_calibration_preserves_formula_expression_order_and_input(tmp_path):
    value = prediction(); before = value.copy()
    expected, _, _ = calibrate_exact_duplicates(value.obsm['spatial'], alpha=.0625, neighbors=8, anisotropy_floor=.35)
    target = calibration.calibrate_prediction(value, output_path=tmp_path / 'result.h5ad')
    result = ad.read_h5ad(target)
    np.testing.assert_array_equal(result.obsm['spatial'], expected.astype(np.float32))
    np.testing.assert_array_equal(result.X, before.X)
    pd.testing.assert_frame_equal(result.obs[['growth_weight']], before.obs[['growth_weight']])
    np.testing.assert_array_equal(value.obsm['spatial'], before.obsm['spatial'])
    assert result.var_names.equals(before.var_names)
    assert target.with_suffix('.calibration_audit.json').is_file()


def test_calibration_audit_failure_rolls_back_only_its_new_output(tmp_path, monkeypatch):
    target = tmp_path / 'result.h5ad'
    def reject(*args, **kwargs):
        raise OSError('simulated audit failure')
    monkeypatch.setattr(calibration, 'dump_json', reject)
    with pytest.raises(OSError, match='audit failure'):
        calibration.calibrate_prediction(prediction(), output_path=target)
    assert not target.exists() and not list(tmp_path.glob('.*.tmp.h5ad'))


def test_calibration_does_not_replace_a_concurrently_published_result(tmp_path, monkeypatch):
    target, link = tmp_path / 'result.h5ad', calibration.os.link
    def competitor(source, destination):
        if Path(destination) == target:
            target.write_bytes(b'other completed prediction')
        return link(source, destination)
    monkeypatch.setattr(calibration.os, 'link', competitor)
    with pytest.raises(FileExistsError):
        calibration.calibrate_prediction(prediction(), output_path=target)
    assert target.read_bytes() == b'other completed prediction'
    assert not list(tmp_path.glob('.*.tmp.h5ad'))


def test_calibration_existing_audit_is_never_overwritten(tmp_path):
    target = tmp_path / 'result.h5ad'
    audit = target.with_suffix('.calibration_audit.json')
    audit.write_bytes(b'existing audit')
    with pytest.raises(FileExistsError):
        calibration.calibrate_prediction(prediction(), output_path=target)
    assert audit.read_bytes() == b'existing audit' and not target.exists()


@pytest.mark.parametrize('kwargs', [dict(neighbors=2.5), dict(neighbors=True), dict(alpha=True),
    dict(alpha=np.nan), dict(anisotropy_floor='bad'), dict(require_no_exact_overlap='False')])
def test_calibration_options_reject_silent_coercion(kwargs):
    with pytest.raises(ValueError):
        calibration.calibrate_prediction(prediction(), **kwargs)


def test_calibration_numpy_options_and_backed_input_remain_supported(tmp_path):
    source = tmp_path / 'source.h5ad'
    prediction().write_h5ad(source)
    backed = ad.read_h5ad(source, backed='r')
    try:
        target = calibration.calibrate_prediction(backed, output_path=tmp_path / 'result.h5ad',
            neighbors=np.int64(8), alpha=np.float64(.0625), require_no_exact_overlap=np.bool_(True))
        result = ad.read_h5ad(target)
        np.testing.assert_array_equal(result.X, backed.X[:])
        assert backed.isbacked
    finally:
        backed.file.close()


def test_calibration_does_not_discard_complex_coordinate_parts():
    value = prediction()
    value.obsm['spatial'] = value.obsm['spatial'].astype(np.complex128) + 1j
    with pytest.raises(ValueError, match='real numeric'):
        calibration.calibrate_prediction(value)
