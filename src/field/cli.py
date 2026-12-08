"""Thin JSON-configured CLI; each operation delegates to one canonical API."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict, is_dataclass
import json
import os
from pathlib import Path
from importlib import import_module


_CALLS = {
    'qc': ('data_preprocessing', 'filter_source'),
    'prepare-source': ('inference.preparation', 'prepare_source'),
    'roi': ('data_preprocessing', 'select_tissue_roi'),
    'cleanup': ('data_preprocessing', 'clean_spatial_components'),
    'transform': ('data_preprocessing', 'apply_spatial_transform'),
    'icpc': ('data_preprocessing', 'run_icpc'),
    'prepare-review': ('data_preprocessing', 'prepare_cluster_review'),
    'review-clusters': ('data_preprocessing', 'review_cluster_pairs'),
    'approve-review': ('data_preprocessing', 'approve_cluster_review'),
    'apply-review': ('data_preprocessing', 'apply_cluster_review'),
    'augment': ('data_preprocessing', 'augment_grid_units'),
    'units': ('data_preprocessing', 'build_training_units'),
    'prepare-flow': ('data_preprocessing', 'prepare_flow_manifest'),
    'audit-splits': ('data_preprocessing', 'audit_slice_split_overlap'),
    'encode': ('encoder', 'embed_source'),
    'calibrate': ('inference.calibration', 'calibrate_prediction'),
    'bundle': ('inference.bundle', 'create_model_file'),
    'plot-spatial': ('visualization', 'plot_spatial_comparison'),
    'plot-markers': ('visualization', 'plot_marker_comparison'),
    'plot-scores': ('visualization', 'plot_nine_metric_scores'),
}
_SPECIAL = ['predict', 'transport', 'evaluate', 'train-fm', 'train-decoder', 'train-endpoint-finetuning']


def _expand(value):
    if isinstance(value, dict): return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list): return [_expand(v) for v in value]
    if isinstance(value, str):
        result = os.path.expanduser(os.path.expandvars(value))
        if '$' in result:
            raise ValueError('Unresolved environment variable: ' + value)
        return result
    return value


def run(command, config_path):
    """Run an operation with paths resolved relative to its JSON configuration."""
    path = Path(config_path).expanduser().resolve()
    config = _expand(json.loads(path.read_text()))
    previous = Path.cwd()
    try:
        # File paths passed through public APIs are now relative to this config.
        os.chdir(path.parent)
        if command in _CALLS:
            module, name = _CALLS[command]
            function = getattr(import_module('field.' + module), name)
            if command in ('cleanup', 'transform', 'roi'):
                import anndata as ad
                destination=Path(config.pop('output_path')).resolve()
                if destination.exists(): raise FileExistsError(destination)
                data=ad.read_h5ad(config.pop('source'))
                if command == 'roi':
                    selection=function(data,**config)
                    result=data[selection.selected_rows].copy()
                    result.uns['spatialt_source_roi']=selection.metadata
                elif command == 'cleanup':
                    result,table=function(data,**config)
                else:
                    result=function(data,**config)
                destination.parent.mkdir(parents=True,exist_ok=True)
                result.write_h5ad(destination,compression='gzip')
                return destination
            if command == 'plot-scores' and isinstance(config.get('result'),str):
                config['result']=json.loads(Path(config['result']).read_text())
            if command == 'plot-scores':
                destination = Path(config['output_path']).resolve()
                if destination.exists():
                    raise FileExistsError(destination)
                config['output_path'] = str(destination)
            if command in ('plot-spatial', 'plot-markers'):
                import anndata as ad
                destination = Path(config['output_path']).resolve()
                if destination.exists():
                    raise FileExistsError(destination)
                config['output_path'] = str(destination)
                datasets = config.pop('datasets')
                if not isinstance(datasets, dict) or not datasets:
                    raise ValueError('datasets must map panel names to H5AD paths')
                with ExitStack() as stack:
                    opened = {}
                    for name, resource in datasets.items():
                        if not isinstance(resource, str):
                            raise ValueError('Every datasets value must be an H5AD path')
                        data = ad.read_h5ad(resource, backed='r')
                        stack.callback(data.file.close)
                        opened[name] = data
                    return function(datasets=opened, **config)
            if command == 'augment':
                import anndata as ad
                import shutil
                import tempfile
                destination = Path(config.pop('output_dir')).resolve()
                if destination.exists():
                    raise FileExistsError(destination)
                with ExitStack() as stack:
                    opened = {}
                    for side in ('source', 'target'):
                        data = ad.read_h5ad(config.pop(side), backed='r')
                        stack.callback(data.file.close)
                        opened[side] = data
                    result = function(**opened, **config)
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = Path(tempfile.mkdtemp(prefix='.' + destination.name + '-', dir=destination.parent))
                try:
                    for name in ('source_cells', 'target_cells', 'source_grids', 'target_grids', 'units'):
                        getattr(result, name).to_csv(temporary / (name + '.csv'), index=False)
                    if destination.exists():
                        raise FileExistsError(destination)
                    temporary.rename(destination)
                finally:
                    if temporary.exists():
                        shutil.rmtree(temporary)
                return destination
            if command == 'units':
                destination = Path(config.pop('output_dir')).resolve()
                if destination.exists():
                    raise FileExistsError(destination)
                result = function(**config)
                result.write(destination)
                return destination
            if command == 'prepare-flow' and isinstance(config.get('transport_config'), dict):
                from .transport import TransportConfig
                config['transport_config'] = TransportConfig(**config['transport_config'])
            if command == 'audit-splits':
                output=config.pop('output_csv',None)
                result=function(**config)
                if output:
                    p=Path(output)
                    if p.exists(): raise FileExistsError(p)
                    p.parent.mkdir(parents=True,exist_ok=True)
                    result.to_csv(p,index=False)
                return {'overlap_records':len(result),'records':result.to_dict('records')}
            if command == 'review-clusters' and 'config' in config:
                from .data_preprocessing import VisionReviewConfig
                config['config'] = VisionReviewConfig(**config['config'])
            return function(**config)
        if command == 'predict':
            from .inference.predict import PredictionConfig, predict
            return predict(PredictionConfig(**config))
        if command == 'transport':
            import numpy as np
            from .transport import TransportConfig, compute_unit_transport, save_transport_cache
            from .common.io import sha256
            source = Path(config.pop('input_npz')).resolve()
            output = config.pop('output_path')
            identity = config.pop('input_identity', {})
            identity['input_npz_sha256'] = sha256(source)
            protocol = TransportConfig(**config.pop('config', {}))
            with np.load(source, allow_pickle=False) as z:
                arrays = {k: z[k] for k in ('q0', 'q1', 's0', 's1')}
                for k in ('source_member_index', 'target_member_index'):
                    if k in z: arrays[k] = z[k]
            result = compute_unit_transport(**arrays, **config, config=protocol)
            save_transport_cache(output, result, input_identity=identity)
            return Path(output)
        if command == 'evaluate':
            from .evaluation import load_frozen_reference, evaluate_prediction
            reference = load_frozen_reference(config.pop('reference'))
            return evaluate_prediction(reference=reference, **config)
        if command in ('train-fm', 'train-decoder', 'train-endpoint-finetuning'):
            from . import training
            name = command.removeprefix('train-').replace('-', '_')
            config_type = {'fm': 'FMTrainingConfig', 'decoder': 'DecoderTrainingConfig', 'endpoint_finetuning': 'EndpointFinetuningConfig'}[name]
            settings = getattr(training, config_type)(**config.pop('config', {}))
            if name == 'endpoint_finetuning':
                from .training.endpoint_data import PreparedEndpointStore
                root = Path(config.pop('prepared_root'))
                plan = json.loads((root / 'PLAN.json').read_text())
                config['endpoint_store'] = PreparedEndpointStore(root, plan, config['decoder_checkpoint'])
            return getattr(training, 'train_' + name)(**config, config=settings)
        raise ValueError('Unknown operation: ' + command)
    finally:
        os.chdir(previous)


def main(argv=None):
    from . import __version__
    parser = argparse.ArgumentParser(description='Field: spatial transcriptomic dynamics with transport and flow matching')
    parser.add_argument('--version', action='version', version=__version__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in sorted(list(_CALLS) + _SPECIAL):
        p = sub.add_parser(name)
        p.add_argument('--config', required=True, help='JSON keyword arguments; relative paths resolve beside JSON')
    args = parser.parse_args(argv)
    result = run(args.command, args.config)
    if is_dataclass(result): result = asdict(result)
    if isinstance(result, Path): print(result)
    elif isinstance(result, dict): print(json.dumps(result, default=str, ensure_ascii=False, indent=2))
    elif result is not None: print(result)
