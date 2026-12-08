"""Renaming must preserve old bundle, credential and frozen-cache contracts."""
import json
import subprocess
import sys
import zipfile
from dataclasses import replace

import pytest

from field import FieldModel, SpatialTModel, create_model_file
from field.data_preprocessing.cluster_review import VisionReviewConfig, _vision_credential
from field.training.reader import mmap_root


def test_public_namespace_is_self_contained():
    code = '''import sys, field
from field import FieldModel
from field.training import train_fm, train_decoder, train_endpoint_finetuning
from field.transport import compute_unit_transport
from field.encoder import embed_source
assert FieldModel.__module__ == 'field.inference.bundle'
assert not any(n == 'spatialt' or n.startswith('spatialt.') for n in sys.modules)
'''
    subprocess.run([sys.executable, '-c', code], check=True)
    subprocess.run([sys.executable, '-m', 'field', '--help'], check=True, capture_output=True)
    assert SpatialTModel is FieldModel


@pytest.mark.parametrize('format_id', ['field.model.v2', 'spatialt.model.v2', 'spatialt.model.v1'])
def test_bundle_format_and_weight_bytes(tmp_path, format_id):
    flow = tmp_path/'flow.pt'; flow.write_bytes(b'unchanged-flow-weights')
    decoder = tmp_path/'decoder.pt'; decoder.write_bytes(b'unchanged-full-decoder')
    new = create_model_file(flow, decoder, tmp_path/'new.pt')
    with zipfile.ZipFile(new) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        assert manifest['format'] == 'field.model.v2'
        manifest['format'] = format_id
        converted = tmp_path/'compatibility.pt'
        with zipfile.ZipFile(converted, 'w') as target:
            for name in archive.namelist():
                target.writestr(name, json.dumps(manifest) if name == 'manifest.json' else archive.read(name))
    if format_id.endswith('v1'):
        with pytest.raises(ValueError, match='Legacy v1/D1'):
            FieldModel.load(converted)
        return
    with FieldModel.load(converted)._extracted() as paths:
        assert paths['flow'].read_bytes() == flow.read_bytes()
        assert paths['decoder'].read_bytes() == decoder.read_bytes()


def test_credential_names_and_explicit_override(monkeypatch):
    config = VisionReviewConfig(base_url='https://example.invalid/v1', model='offline')
    for key in ['FIELD_VISION_API_KEY', 'SPATIALT_VISION_API_KEY', 'CUSTOM_TEST_KEY']:
        monkeypatch.delenv(key, raising=False)
    assert _vision_credential(config) is None
    monkeypatch.setenv('SPATIALT_VISION_API_KEY', 'legacy-dummy')
    assert _vision_credential(config) == 'legacy-dummy'
    monkeypatch.setenv('FIELD_VISION_API_KEY', 'new-dummy')
    assert _vision_credential(config) == 'new-dummy'
    assert _vision_credential(replace(config, api_key_env='CUSTOM_TEST_KEY')) is None
    assert _vision_credential(replace(config, api_key_env='SPATIALT_VISION_API_KEY')) == 'legacy-dummy'


def test_mmap_names_preserve_frozen_plan(tmp_path, monkeypatch):
    cache = tmp_path/'cache'; cache.mkdir()
    wrong = tmp_path/'wrong'; wrong.mkdir()
    (tmp_path/'PLAN.json').write_text(json.dumps({'decoder_mmap_root': str(cache)}))
    monkeypatch.delenv('FIELD_DECODER_MMAP_ROOT', raising=False)
    monkeypatch.setenv('SPATIALT_DECODER_MMAP_ROOT', str(cache))
    assert mmap_root(tmp_path) == cache
    monkeypatch.setenv('SPATIALT_DECODER_MMAP_ROOT', str(wrong))
    monkeypatch.setenv('FIELD_DECODER_MMAP_ROOT', str(cache))
    assert mmap_root(tmp_path) == cache
    monkeypatch.setenv('FIELD_DECODER_MMAP_ROOT', str(wrong))
    with pytest.raises(AssertionError, match='frozen PLAN'):
        mmap_root(tmp_path)
