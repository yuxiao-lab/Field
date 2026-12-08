"""Read existing human embryo FM resources through Field without training."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd

from field.common.schema import Normalization
from field.training.dataset import CachedFlowDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    report = {'models': {}, 'training_performed': False}
    for name in ['scratch_fixed46', 'scratch_inner38', 'transfer_fixed46', 'transfer_inner38']:
        root = args.root/name
        plan = json.loads((root/'PLAN.json').read_text())
        fm = pd.read_csv(root/'views/fm_input_manifest.csv')
        Normalization.load(root/'views/normalization.npz')
        result = {'normalization_load': 'PASS', 'dataset': {}, 'direct_transport_read': {}}
        for split in sorted(set(fm.split)):
            kwargs = dict(stage_order=plan['stage_order'], stage_time_map=plan['stage_time_map'],
                          frames_dir=root/'frames', normalization_path=root/'views/normalization.npz',
                          spatial_coordinate_mode='slice_center_rms', source_context_mode='cluster',
                          knn_context_k=32)
            dataset = CachedFlowDataset(root/'views', [split], **kwargs)
            result['dataset'][split] = dict(n_units=len(dataset.manifest),
                n_pairs=len(set(dataset.manifest.pair_id)), state_dim=dataset.state_dim,
                time_feature_dim=dataset.time_feature_dim, stage_order=dataset.stage_values,
                stage_time_map=dataset.stage_time_map)
            first = dataset.manifest.iloc[0]
            try:
                count = dataset.unit_pair_count(0)
                result['direct_transport_read'][split] = dict(status='PASS', n_pairs=count)
            except Exception as exc:
                result['direct_transport_read'][split] = dict(status='INCOMPATIBLE',
                    error_type=type(exc).__name__, message=str(exc), pair_file=str(first.pair_file))
            sidecar = Path(first.pair_file).with_suffix('.json')
            metadata = json.loads(sidecar.read_text())
            result.setdefault('transport_metadata_fields', list(metadata))
            cache = Path(first.source_cache_file)
            result.setdefault('encoder_sidecar', dict(current_schema_present=cache.with_suffix('.metadata.json').exists(),
                saved_schema_present=cache.with_suffix('.embedding.json').exists()))
            del dataset
            gc.collect()
        report['models'][name] = result
        print(name, json.dumps(result['direct_transport_read']), flush=True)
    (args.output/'field_resource_probe.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
