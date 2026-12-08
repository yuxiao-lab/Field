import json

import numpy as np
import pandas as pd
import pytest

from field.training import FMTrainingConfig, train_fm
from field.training import fm
from field.training._unit_levels import matches_unit_level
from field.training.dataset import CachedFlowDataset
from field.training.fm_math import REPORT_METRICS, summarize_units
from test_training_entrypoints import prepared


def test_legacy_cluster_filter_preserves_single_and_grid_membership_order(tmp_path):
    root, _, _, _, template = prepared(tmp_path)
    levels = ['grid6', 'single', 'whole_slice', 'grid4', 'grid5', 'single']
    frame = pd.concat([template] * len(levels), ignore_index=True)
    frame['unit_id'] = [f'p::{i}' for i in range(len(levels))]
    frame['unit_level'] = ['whole_slice' if x == 'whole_slice' else 'cluster' for x in levels]
    frame.to_csv(root/'fm_input_manifest.csv', index=False)
    options = dict(stage_order=['E9.5', 'E10.5'], unit_levels=['cluster'])
    old = CachedFlowDataset(root, ['train'], **options)
    frame['unit_level'] = levels
    frame.to_csv(root/'fm_input_manifest.csv', index=False)
    new = CachedFlowDataset(root, ['train'], **options)
    assert old.manifest.unit_id.tolist() == new.manifest.unit_id.tolist() == ['p::0', 'p::1', 'p::3', 'p::4', 'p::5']
    assert old.manifest.split.tolist() == new.manifest.split.tolist()
    assert all(unit['unit_level_id'] == 0 for unit in new.units)


@pytest.mark.parametrize('stored', ['cluster', 'grid4', 'multi', 'composite'])
def test_explicit_single_is_not_historical_nonwhole_group(stored):
    assert not matches_unit_level(stored, 'single')
    assert matches_unit_level(stored, 'cluster')


def test_explicit_single_filter_excludes_legacy_mixed_cluster(tmp_path):
    root, _, _, _, _ = prepared(tmp_path)
    with pytest.raises(ValueError, match='No cached UOT units'):
        CachedFlowDataset(root, ['train'], stage_order=['E9.5', 'E10.5'], unit_levels=['single'])


def metric_frame(rows):
    return pd.DataFrame([
        dict(pair_id=pair, T1_stage='E9.5', T2_stage='E10.5', unit_level=level,
             **{metric: value for metric in REPORT_METRICS})
        for pair, level, value in rows
    ])


def test_summary_retains_original_per_pair_weights_after_kind_rename():
    rows = [('a', 'single', 1.), ('a', 'grid4', 3.), ('a', 'whole_slice', 100.),
            ('b', 'grid6', 8.), ('c', 'whole_slice', 500.)]
    new = metric_frame(rows)
    old = new.copy()
    old.loc[old.unit_level != 'whole_slice', 'unit_level'] = 'cluster'
    before = summarize_units(old, FMTrainingConfig())
    after = summarize_units(new, FMTrainingConfig())
    assert before == after
    assert after['pair_gene_objective'] == 5.
    assert after['n_pairs'] == 2


def test_whole_fallback_is_global_and_retains_pair_weights():
    frame = metric_frame([('a', 'whole_slice', 1.), ('a', 'whole', 3.), ('b', 'whole', 8.)])
    actual = summarize_units(frame, FMTrainingConfig())
    assert actual['pair_gene_objective'] == 5.
    assert actual['n_pairs'] == 2


def test_fm_signature_records_effective_validation_and_blocks_changed_semantics(tmp_path, monkeypatch):
    root, cfg, _, _, template = prepared(tmp_path)
    val = pd.concat([template] * 3, ignore_index=True)
    val['split'], val['pair_id'] = 'val', 'v'
    val['unit_id'] = ['v::s', 'v::g', 'v::w']
    val['unit_level'] = ['single', 'grid4', 'whole_slice']
    pd.concat([template, val], ignore_index=True).to_csv(root/'fm_input_manifest.csv', index=False)
    output = tmp_path/'run'
    train_fm(root, output, cfg, stage_order=['E9.5', 'E10.5'])
    protocol = json.loads((output/'config.json').read_text())
    assert protocol['validation_unit_ids'] == ['v::s', 'v::g']
    assert protocol['validation_summary_policy'] == 'original_nonwhole_cluster_level_v1'
    original = fm.training_signature
    def obsolete_signature(config, *files):
        changed = dict(config)
        changed['validation_unit_ids'] = ['v::s']
        return original(changed, *files)
    monkeypatch.setattr(fm, 'training_signature', obsolete_signature)
    before = (output/'config.json').read_bytes()
    with pytest.raises(ValueError, match='different configuration or resources'):
        train_fm(root, output, cfg, stage_order=['E9.5', 'E10.5'])
    assert (output/'config.json').read_bytes() == before
