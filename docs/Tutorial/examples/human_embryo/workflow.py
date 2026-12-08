"""Bind the completed human embryo inputs and parameters to explicit new Field runs."""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import json
import shutil

import pandas as pd


_CONFIG = Path(__file__).resolve().parents[2] / 'configs/human_embryo_modules.json'
_METRICS = ('DES', 'DCS', 'MMDS', 'CSS', 'SDDS', 'ODS', 'TSRS', 'NFS', 'CNS', 'Overall')
_PATH_KEYS = {
    'source_h5ad', 'source_cache', 'flow_checkpoint', 'decoder_checkpoint',
    'parent_flow_checkpoint', 'normalization', 'output_path', 'source_frame',
    'truth_directory', 'nfs_directory', 'scale_provenance',
}


def _settings(model):
    """Load the packaged parameters for an original scratch or transfer result."""
    values = json.loads(_CONFIG.read_text())
    if model not in values['models']:
        raise ValueError("model must be 'scratch' or 'transfer'")
    return values, values['models'][model]


def _root(result_dir):
    """Resolve a copied bundle or the installer's linked resource view."""
    result = Path(result_dir).expanduser().resolve()
    if not result.is_dir():
        raise FileNotFoundError(result)
    manifest = result / 'path_map.json'
    if manifest.is_symlink():
        resolved = manifest.resolve(strict=True)
        if resolved.name != 'path_map.json':
            raise ValueError('Linked human resources must identify their bundle path map')
        result = resolved.parent
    return result


def _resolve(root, value):
    """Resolve bundled inputs without changing immutable historical audit records."""
    filename, separator, fragment = str(value).partition('#')
    path = Path(filename).expanduser()
    mapping = _path_map(str(root))
    if filename in mapping:
        path = root / mapping[filename]
    elif not path.is_absolute():
        path = root / path
    elif not path.is_relative_to(root):
        raise ValueError(f'Unbundled historical input: {filename}')
    path = path.resolve()
    if not path.is_relative_to(root):
        raise ValueError('Human inputs must resolve inside resources/human_reference')
    return str(path) + (separator + fragment if separator else '')


@lru_cache(maxsize=8)
def _path_map(root):
    """The bundle maps original paths to copied files; source records remain exact."""
    path = Path(root) / 'path_map.json'
    if not path.is_file():
        return {}
    record = json.loads(path.read_text())
    if record.get('schema') != 'field.human_reference.path_map.v1':
        raise ValueError('Unsupported human reference path map')
    mapping = record['paths']
    for relative in mapping.values():
        path = Path(relative)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Human reference mappings must stay inside the bundle')
    return mapping


def _resolve_table(root, frame):
    for key in ('pair_file', 'source_cache_file', 'target_cache_file',
                'T1_h5ad', 'T2_h5ad', 'membership_file'):
        if key in frame:
            frame[key] = frame[key].map(lambda value: _resolve(root, value) if value else value)
    return frame


def load_run(result_dir, model='scratch', resource_dir=None):
    """Return the packaged descriptors for the selected completed model."""
    _, settings = _settings(model)
    root = _root(result_dir)
    result = deepcopy(settings)
    result['result_dir'] = str(root)
    result['resource_dir'] = str(Path(resource_dir).resolve()) if resource_dir is not None else None
    result['paths'] = {key: _resolve(root, value) for key, value in settings['paths'].items()}
    for pair in result['pairs']:
        for group in ('prediction_config', 'reference_config'):
            for key in _PATH_KEYS & pair[group].keys():
                value = pair[group][key]
                if isinstance(value, str):
                    pair[group][key] = _resolve(root, value)
        for key in ('completion_json', 'run_completion_json', 'evaluation_json', 'observed_h5ad'):
            pair[key] = _resolve(root, pair[key])
    return result


def read_pairs(result_dir):
    """Read the saved 63-pair split and expose its actual processed input paths."""
    settings, _ = _settings('scratch')
    root = _root(result_dir)
    frame = pd.read_csv(root / settings['pair_manifest'], keep_default_na=False)
    if len(frame) != 63 or not frame['pair_id'].is_unique:
        raise ValueError('Expected the completed 63-pair manifest')
    for key in ('T1_h5ad', 'T2_h5ad'):
        frame[key] = frame[key].map(lambda value: _resolve(root, value))
    frame['split'] = frame['inner_split']
    frame['source_h5ad'] = frame['T1_h5ad']
    frame['target_h5ad'] = frame['T2_h5ad']
    return frame


def load_training_resources(result_dir, model='scratch'):
    """Return saved resource paths and locally packaged scientific parameters."""
    run = load_run(result_dir, model)
    return dict(run['paths'], group=run['group'], arm=run['arm'],
                stage_order=run['stage_order'], stage_time_map=run['stage_time_map'],
                selected_epochs=run['selected_epochs'], config=run['parameters']['fm'])


def load_stage_config(result_dir, model='scratch', stage='fm'):
    """Read a stage's fixed parameters from the configuration shipped with Field."""
    run = load_run(result_dir, model)
    if stage not in run['parameters']:
        raise ValueError("stage must be 'fm', 'decoder' or 'endpoint'")
    values = load_training_resources(result_dir, model)
    values['config'] = run['parameters'][stage]
    values['stage'] = stage
    return values


def read_units(result_dir, model='scratch'):
    """Read the accepted unit manifest from the completed transport stage."""
    resources = load_training_resources(result_dir, model)
    frame = pd.read_csv(Path(resources['flow_dir']) / 'eligible_unit_manifest.csv', keep_default_na=False)
    if not frame['unit_id'].is_unique or set(frame['split']) != {'train', 'val'}:
        raise ValueError('Invalid completed unit manifest')
    return _resolve_table(_root(result_dir), frame)


def read_transport(result_dir, model='scratch'):
    """Read saved OT draws and their exact section-cache references."""
    resources = load_training_resources(result_dir, model)
    root = _root(result_dir)
    frame = pd.read_csv(Path(resources['flow_dir']) / 'fm_input_manifest.csv', keep_default_na=False)
    return _resolve_table(root, frame)


def read_history(result_dir, model='scratch', stage='fm'):
    """Read the original saved FM, decoder or endpoint training history."""
    resources = load_training_resources(result_dir, model)
    if stage not in ('fm', 'decoder', 'endpoint'):
        raise ValueError("stage must be 'fm', 'decoder' or 'endpoint'")
    return pd.read_csv(resources[stage + '_history'])


def read_scores(result_dir, model='scratch'):
    """Read the selected original model's twelve saved test scores."""
    settings, model_settings = _settings(model)
    root = _root(result_dir)
    frame = pd.read_csv(root / settings['scores'])
    frame = frame.loc[frame['arm'].eq(model_settings['arm'])].sort_values('pair_index').reset_index(drop=True)
    if len(frame) != 12 or not frame['pair_id'].is_unique or not set(_METRICS) <= set(frame.columns):
        raise ValueError('Expected twelve complete nine-metric results')
    frame['metrics_path'] = frame['metrics_path'].map(lambda value: _resolve(root, value))
    return frame


def read_evaluation(result_dir, model, pair_id):
    """Read one saved nine-metric evaluation without recomputing its reference."""
    run = load_run(result_dir, model)
    selected = [pair for pair in run['pairs'] if pair['pair_id'] == pair_id]
    if len(selected) != 1:
        raise KeyError(pair_id)
    result = json.loads(Path(selected[0]['evaluation_json']).read_text())
    if result.get('metric_count') != 9 or result.get('pair_key') != pair_id:
        raise ValueError('Saved evaluation does not match the requested pair')
    return result


def execution_paths(reference_run, output_dir, model='scratch'):
    """Separate new outputs from the explicitly selected completed reference run."""
    reference = _root(reference_run)
    output = Path(output_dir).expanduser().resolve()
    if reference == output or reference in output.parents or output in reference.parents:
        raise ValueError('output_dir must be separate from reference_run, including parent directories')
    run = load_run(reference, model)
    root = output / model
    return dict(prepared_root=root / 'prepared', root=root,
                units_dir=root / 'units', flow_dir=root / 'flow', fm_dir=root / 'fm',
                decoder_dir=root / 'decoder', endpoint_dir=root / 'endpoint',
                endpoint_prepared_root=root / 'endpoint_prepared',
                prediction_dir=root / 'predictions', evaluation_dir=root / 'evaluation',
                selection_file=root / 'selected_model.json')


def build_units_for_run(reference_run, output_dir, model='scratch'):
    """Rebuild reviewed units and retain the completed run's explicit standalone-single exclusions."""
    from examples.input_workflow import build_units
    settings, _ = _settings(model)
    protocol = settings['reproduction']
    paths = execution_paths(reference_run, output_dir, model)
    pairs = read_pairs(reference_run)
    units = build_units(pairs, paths['units_dir'], **protocol['build_options'])
    excluded = units.unit_id.isin(protocol['excluded_single_unit_ids'])
    if not units.loc[excluded, 'unit_level'].eq('single').all():
        raise ValueError('The declared exclusions must be standalone single units')
    if set(units.loc[excluded, 'unit_id']) != set(protocol['excluded_single_unit_ids']):
        raise ValueError('The rebuilt population lacks an explicitly excluded single unit')
    active = units.loc[~excluded].copy()
    group = settings['models'][model]['group']
    expected_path = _root(reference_run) / protocol['unit_manifest'].format(group=group)
    expected = pd.read_csv(expected_path, keep_default_na=False)
    columns = ['pair_id', 'unit_level', 'n_T1', 'n_T2', 'T1_cell_ids_sha256',
               'T2_cell_ids_sha256', 'exact_membership_key', 'split']
    actual = active.loc[active.split.isin(['train', 'val'])].set_index('unit_id')[columns].sort_index()
    expected = expected.set_index('unit_id')[columns].sort_index()
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
    active.to_csv(paths['units_dir'] / 'active_units.csv', index=False)
    units.loc[excluded].to_csv(paths['units_dir'] / 'excluded_single_units.csv', index=False)
    return active


def encoder_sections(reference_run, model='scratch'):
    """Expose the exact frozen section encodings used by the completed run without refitting them."""
    run = load_run(reference_run, model)
    prepared = Path(run['paths']['prepared_root'])
    sections = json.loads((prepared / 'sections.json').read_text())
    rows = []
    for section in sections:
        cache = prepared / 'data/cache/sections' / (section['section'] + '.npz')
        metadata_path = cache.with_suffix('.metadata.json')
        metadata = json.loads(metadata_path.read_text())
        if (not cache.is_file() or metadata.get('embedding_dim') != 512
                or metadata.get('target_T2_used') is not False
                or metadata.get('frozen_model') is not True):
            raise ValueError('The fixed encoder cache lacks verified frozen source-only provenance')
        rows.append(dict(sample_id=section['section'], split=section['split'], cache_file=str(cache),
                         encoder_metadata_file=str(metadata_path), original_h5ad=section['original_h5ad']))
    table = pd.DataFrame(rows)
    if table.sample_id.duplicated().any() or not set(table.split) <= {'train', 'val'}:
        raise ValueError('Fixed training encodings must have unique train/validation section identities')
    return table


def transport_arguments(reference_run, model='scratch'):
    """Bind current-solver settings for an explicitly requested OT recomputation."""
    from field.transport import TransportConfig
    settings, _ = _settings(model)
    run = load_run(reference_run, model)
    flow = Path(run['paths']['flow_dir'])
    return dict(normalization_path=flow / 'normalization.npz',
                normalization_metadata=flow / 'normalization.metadata.json',
                frame_policy='human_fixed_frames', frames_dir=flow / 'frames',
                transport_config=TransportConfig(**settings['reproduction']['transport']),
                numerical_failure_policy='skip')


def prepare_transport_for_run(reference_run, output_dir, units, model='scratch'):
    """Reuse the completed mixed-protocol OT supervision after exact rebuilt-unit membership checks."""
    from field.common.io import sha256
    from field.transport import load_transport_cache
    settings, snapshot = _settings(model)
    paths = execution_paths(reference_run, output_dir, model)
    run = load_run(reference_run, model)
    original = Path(run['paths']['flow_dir'])
    output = paths['flow_dir']
    if output.exists():
        raise FileExistsError(output)
    expected = pd.read_csv(_root(reference_run) / settings['reproduction']['unit_manifest'].format(
        group=snapshot['group']), keep_default_na=False)
    columns = ['pair_id', 'split', 'n_T1', 'n_T2', 'T1_cell_ids_sha256', 'T2_cell_ids_sha256', 'exact_membership_key']
    development = units.loc[units.split.isin(['train', 'val'])]
    pd.testing.assert_frame_equal(development.set_index('unit_id')[columns].sort_index(),
                                  expected.set_index('unit_id')[columns].sort_index(), check_dtype=False)
    accepted = read_transport(reference_run, model)
    excluded = pd.read_csv(original / 'excluded_numerical_units.csv', keep_default_na=False)
    if (set(development.unit_id) != set(accepted.unit_id) | set(excluded.unit_id)
            or set(accepted.unit_id) & set(excluded.unit_id)):
        raise ValueError('Accepted and numerically excluded OT units do not partition the development population')
    complete = json.loads((original / 'COMPLETE.json').read_text())
    if complete.get('training_ready') is not True or complete['n_units_kept'] != len(accepted):
        raise ValueError('The selected completed transport run is not training-ready')
    for row in accepted.itertuples(index=False):
        cache = Path(row.pair_file)
        audit = json.loads(cache.with_suffix('.json').read_text())
        if not cache.is_file() or not audit.get('payload_sha256'):
            raise ValueError('A fixed OT cache or its recorded payload identity is missing')
        load_transport_cache(cache, input_identity=audit['input_identity'],
                             protocol=audit['transport_protocol'])
    output.mkdir(parents=True)
    for item in original.iterdir():
        if item.is_file():
            shutil.copy2(item, output / item.name)
    # Training APIs consume concrete paths. Rewrite only new output manifests;
    # cache sidecars retain their original signed identity and payload hashes.
    for manifest in output.glob('*.csv'):
        frame = pd.read_csv(manifest, keep_default_na=False, dtype=str)
        _resolve_table(_root(reference_run), frame).to_csv(manifest, index=False)
    (output / 'frames').symlink_to(original / 'frames', target_is_directory=True)
    audit = dict(reference_run=str(_root(reference_run)), original_flow=str(original),
                 original_manifest_sha256=sha256(original / 'fm_input_manifest.csv'),
                 copied_manifest_sha256=sha256(output / 'fm_input_manifest.csv'),
                 unit_memberships_equal=True, OT_recomputed=False,
                 original_files_modified=False, n_units_kept=len(accepted),
                 numerical_excluded_units=excluded.unit_id.tolist(),
                 protocol_versions=complete['protocol_versions'])
    (output / 'FIXED_TRANSPORT_INPUTS.json').write_text(json.dumps(audit, indent=2) + '\n')
    return output


def prepare_training_inputs(reference_run, output_dir, model='scratch'):
    """Create portable decoder inputs and lossless mmap arrays in the new run."""
    from field.training.cache_io import convert_mmap
    paths = execution_paths(reference_run, output_dir, model)
    run = load_run(reference_run, model)
    original = Path(run['paths']['prepared_root'])
    prepared = paths['prepared_root']
    prepared.mkdir(parents=True, exist_ok=True)
    for name in ('data', 'resources', 'decoder', 'frames'):
        destination = prepared / name
        source = original / name
        if destination.is_symlink():
            if destination.resolve() != source.resolve():
                raise ValueError(f'Prepared input differs: {destination}')
        elif destination.exists():
            raise FileExistsError(destination)
        else:
            destination.symlink_to(source, target_is_directory=True)
    sections = json.loads((original / 'sections.json').read_text())
    shutil.copy2(original / 'sections.json', prepared / 'sections.json')
    # Source identities include the installation path and timestamp. Recreate
    # these derived views with the existing bitwise-verified Field converter.
    mmap_root = Path(output_dir).expanduser().resolve() / 'human_reference_mmap'
    for section in sections:
        source = prepared / 'data/cache/sections' / (section['section'] + '.npz')
        convert_mmap(source, mmap_root, 'arrays')
        convert_mmap(source.with_name(section['section'] + '.counts.npz'), mmap_root, 'csr')
    plan = json.loads((original / 'PLAN.json').read_text())
    plan.update(decoder_mmap_root=str(mmap_root), data_cache_parent=str(prepared),
                decoder_statistics=str(prepared / 'decoder/train_gene_statistics.npz'))
    (prepared / 'PLAN.json').write_text(json.dumps(plan, indent=2) + '\n')
    return prepared


def training_arguments(reference_run, output_dir, model='scratch', resource_dir=None):
    """Return native Field configurations and explicit input paths for the original training protocol."""
    from field.training import FMTrainingConfig, DecoderTrainingConfig, EndpointFinetuningConfig
    settings, snapshot = _settings(model)
    run = load_run(reference_run, model)
    paths = execution_paths(reference_run, output_dir, model)
    prepare_training_inputs(reference_run, output_dir, model)
    parameters = snapshot['parameters']
    result = dict(fm_config=FMTrainingConfig(**parameters['fm']),
                  decoder_config=DecoderTrainingConfig(**parameters['decoder']),
                  endpoint_config=EndpointFinetuningConfig(**parameters['endpoint']),
                  common=dict(stage_order=snapshot['stage_order'], stage_time_map=snapshot['stage_time_map'],
                              normalization_path=paths['flow_dir'] / 'normalization.npz',
                              frames_dir=paths['flow_dir'] / 'frames'),
                  pretrained_fm=None, pretrained_decoder=None,
                  gene_panel=Path(run['paths']['gene_panel']), statistics_path=Path(run['paths']['statistics_path']))
    for key in ('gene_panel', 'statistics_path'):
        if not result[key].is_file():
            raise FileNotFoundError(result[key])
    if model == 'transfer':
        if resource_dir is None:
            raise ValueError('Transfer requires the resource_dir shown explicitly in the notebook')
        for stage in ('fm', 'decoder'):
            relative = settings['reproduction']['pretrained_initialization'][stage]
            result['pretrained_' + stage] = (Path(resource_dir) / relative).resolve(strict=True)
    return result


def prepare_endpoint_inputs(reference_run, output_dir, model='scratch'):
    """Bind the new accepted OT population to the completed run's fixed expression resources."""
    from examples.input_workflow import bind_transport
    paths = execution_paths(reference_run, output_dir, model)
    return bind_transport(paths['prepared_root'], paths['flow_dir'],
                          endpoint_root=paths['endpoint_prepared_root'])


def prediction_config_for_run(reference_run, output_dir, selection, pair_id, model='scratch'):
    """Reuse the fixed independent T1 inputs while binding every model and output to the new run."""
    from field import PredictionConfig
    paths = execution_paths(reference_run, output_dir, model)
    run = load_run(reference_run, model)
    selected = [p for p in run['pairs'] if p['pair_id'] == pair_id]
    if len(selected) != 1:
        raise KeyError(pair_id)
    config = deepcopy(selected[0]['prediction_config'])
    for key, selection_key in [('flow_checkpoint', 'flow_checkpoint'),
                               ('decoder_checkpoint', 'decoder_checkpoint'),
                               ('parent_flow_checkpoint', 'fm_checkpoint')]:
        path = Path(selection[selection_key]).resolve(strict=True)
        if paths['root'] not in path.parents:
            raise ValueError(f'{key} must come from this new output run')
        config[key] = str(path)
    config.update(normalization=str(paths['flow_dir'] / 'normalization.npz'),
                  output_path=str(paths['prediction_dir'] / pair_id / 'prediction.h5ad'))
    return PredictionConfig(**config)


def reference_for_pair(reference_run, pair_id, model='scratch'):
    """Return the exact frozen evaluation reference and sampling key used by the completed test pair."""
    from field.evaluation import FrozenReferenceConfig
    run = load_run(reference_run, model)
    selected = [p for p in run['pairs'] if p['pair_id'] == pair_id]
    if len(selected) != 1:
        raise KeyError(pair_id)
    values = selected[0]['reference_config']
    return FrozenReferenceConfig(**values), values['sampling_key']
