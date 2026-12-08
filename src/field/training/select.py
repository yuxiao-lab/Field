"""Select prespecified FM and decoder checkpoints without consulting test scores."""
from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path
import json
import math

import pandas as pd
import torch

from field.common.io import sha256

STRATEGIES = ('mouse_epochs', 'fixed_50_100', 'internal_val')
_INITIALIZATIONS = ('scratch', 'mouse_pretrained')
_BUDGETS = {'mouse_epochs': (49, 85), 'fixed_50_100': (50, 100), 'internal_val': (50, 100)}


def six_arm_specs():
    """Return the six initialization/selection policies and their training budgets."""
    return [dict(name=f'{mode}_{strategy}', initialization=mode, strategy=strategy,
                 fm_epochs=_BUDGETS[strategy][0], decoder_epochs=_BUDGETS[strategy][1],
                 endpoint_finetuning_epochs=50, validation_used=strategy == 'internal_val')
            for mode in _INITIALIZATIONS for strategy in STRATEGIES]


def _integer(value, name):
    """Require a positive epoch without truncating fractional or boolean values."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _finite(value, name):
    """Require a finite real selection value."""
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f'{name} must be finite and real')
    return float(value)


def _mapping(value, name):
    """Require a metadata mapping with an actionable error."""
    if not isinstance(value, Mapping):
        raise ValueError(f'{name} must be a mapping')
    return value


def _signature(value):
    """Require a recorded run signature rather than accepting missing provenance."""
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('Missing or invalid training signature')
    return value


def _stamp(path):
    """Identify files that must remain unchanged while selection is in progress."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _read(path, identities, kind):
    """Read a checkpoint or sidecar and retain its file identity."""
    if not path.is_file():
        raise FileNotFoundError(path)
    identities[path] = _stamp(path)
    if kind == 'checkpoint':
        value = torch.load(path, map_location='cpu', weights_only=False)
    elif kind == 'json':
        value = json.loads(path.read_text())
    else:
        return pd.read_csv(path, float_precision='round_trip',
                           dtype={'unit_id': str, 'pair_id': str, 'split': str})
    return _mapping(value, str(path))


def _history(frame, epoch, name):
    """Check that a training log contains a complete, ordered epoch sequence."""
    if 'epoch' not in frame or frame.empty:
        raise ValueError(f'{name} lacks epoch history')
    epochs = [_integer(value, f'{name} epoch') for value in frame.epoch]
    if epochs != list(range(1, len(epochs) + 1)) or epoch > len(epochs):
        raise ValueError(f'{name} epochs are incomplete or out of order')


def _best_epoch(frame, column, min_delta=0.):
    """Replay the trainer's strict improvement rule, including its tie behavior."""
    if column not in frame:
        raise ValueError(f'Missing validation objective: {column}')
    best, selected = float('inf'), None
    for epoch, value in zip(frame.epoch, frame[column]):
        score = _finite(value, column)
        if score < best - min_delta:
            best, selected = score, int(epoch)
    return selected, best


def _manifest(frame, validation):
    """Check parent-pair train/val separation in the recorded FM population."""
    required = ('unit_id', 'pair_id', 'split')
    if any(key not in frame for key in required) or frame.empty:
        raise ValueError('FM snapshot lacks unit, pair or split metadata')
    if frame[list(required)].isna().any().any() or any(
            not str(value).strip() for key in required for value in frame[key]):
        raise ValueError('FM snapshot contains empty identities')
    if frame.unit_id.duplicated().any() or not set(frame.split) <= {'train', 'val'}:
        raise ValueError('FM snapshot contains duplicate units or independent test rows')
    if not frame.split.eq('train').any() or frame.split.eq('val').any() != validation:
        raise ValueError('FM train/val population differs from the selection policy')
    if frame.groupby('pair_id').split.nunique().gt(1).any():
        raise ValueError('FM parent pair appears in both train and val')


def _payload(payload, name, stage):
    """Reject non-training and incomplete checkpoint payloads."""
    for flag in ('diagnostic_only', 'engineering_only', 'not_for_deployment'):
        if payload.get(flag):
            raise ValueError(f'{name} is a diagnostic checkpoint, not a six-arm training result')
    if payload.get('training_stage', stage) != stage or any(
            key in payload for key in ('endpoint_finetuning_epoch', 'h3_epoch', 'final50_arm')):
        raise ValueError(f'{name} is not a {stage} training checkpoint')
    weights = _mapping(payload.get('model_state_dict'), f'{name} model_state_dict')
    if not weights or any(not isinstance(v, torch.Tensor) for v in weights.values()):
        raise ValueError(f'{name} lacks model tensors')
    return _integer(payload.get('epoch'), f'{name} epoch')


def _run_metadata(directory, protocol_name, history_name, epoch, validation, identities):
    """Read the run configuration and history, requiring completion for val selection."""
    protocol = _read(directory / protocol_name, identities, 'json')
    config = _mapping(protocol.get('config'), 'training config')
    signature = _signature(protocol.get('signature'))
    history = _read(directory / history_name, identities, 'csv')
    _history(history, epoch, history_name)
    budget = _integer(config.get('epochs'), 'configured epochs')
    if epoch > budget or len(history) > budget:
        raise ValueError('Checkpoint/history exceeds the configured training budget')
    complete = None
    if validation:
        complete = _read(directory / 'COMPLETE.json', identities, 'json')
        if complete.get('signature') != signature:
            raise ValueError('Completion record belongs to a different run')
    return protocol, config, history, complete


def select_training_checkpoints(fm_dir, decoder_dir, strategy):
    """Verify fixed or completed internal-val checkpoints and return immutable identities."""
    if strategy not in STRATEGIES:
        raise ValueError(f'Unknown checkpoint policy: {strategy}')
    fm_dir, decoder_dir = Path(fm_dir), Path(decoder_dir)
    validation = strategy == 'internal_val'
    fm_budget, decoder_budget = _BUDGETS[strategy]
    fm = fm_dir / 'checkpoints' / ('best_gene.pt' if validation else f'epoch_{fm_budget:04d}.pt')
    decoder = decoder_dir / ('best_decoder_checkpoint.pt' if validation else f'decoder_epoch_{decoder_budget:03d}.pt')
    identities = {}
    flow_payload = _read(fm, identities, 'checkpoint')
    fm_epoch = _payload(flow_payload, 'FM', 'fm')
    decoder_payload = _read(decoder, identities, 'checkpoint')
    decoder_epoch = _payload(decoder_payload, 'Decoder', 'decoder')
    if not validation and (fm_epoch, decoder_epoch) != (fm_budget, decoder_budget):
        raise ValueError('Checkpoint epoch differs from the prespecified policy')
    if validation and (fm_epoch > fm_budget or decoder_epoch > decoder_budget):
        raise ValueError('Internal-val checkpoint exceeds the six-arm training budget')

    fp, fc, fh, ff = _run_metadata(fm_dir, 'config.json', 'metrics.csv', fm_epoch, validation, identities)
    dp, dc, dh, df = _run_metadata(decoder_dir, 'protocol.json', 'decoder_train_log.csv', decoder_epoch, validation, identities)
    args = _mapping(flow_payload.get('args'), 'FM args')
    initialization = args.get('initialization')
    if initialization not in _INITIALIZATIONS or any(value != initialization for value in (
            decoder_payload.get('initialization'), fc.get('initialization'), dc.get('initialization'))):
        raise ValueError('FM and decoder initialization must match the same experimental arm')
    if decoder_payload.get('body_frozen') is not (initialization == 'mouse_pretrained'):
        raise ValueError('Decoder body_frozen differs from its initialization')
    if flow_payload.get('signature') != fp['signature']:
        raise ValueError('FM checkpoint belongs to a different training run')
    decoder_binding = 'checkpoint_signature' if 'signature' in decoder_payload else 'legacy_sidecars'
    if 'signature' in decoder_payload and decoder_payload['signature'] != dp['signature']:
        raise ValueError('Decoder checkpoint belongs to a different training run')
    if flow_payload.get('model_type') != 'SharedStageFlowModel':
        raise ValueError('FM checkpoint has an unsupported model type')
    model_config = _mapping(flow_payload.get('model_config'), 'FM model_config')
    if _integer(model_config.get('gene_latent_dim'), 'FM latent dimension') != _integer(
            decoder_payload.get('input_dim'), 'decoder input dimension'):
        raise ValueError('FM and decoder molecular dimensions differ')

    snapshot = _read(fm_dir / 'fm_input_manifest_snapshot.csv', identities, 'csv')
    _manifest(snapshot, validation)
    if 'validation_unit_ids' in fp:
        ids = fp['validation_unit_ids']
        if (not isinstance(ids, list) or any(not isinstance(value, str) for value in ids)
                or len(ids) != len(set(ids)) or bool(ids) != validation
                or not set(ids) <= set(snapshot.loc[snapshot.split.eq('val'), 'unit_id'].astype(str))):
            raise ValueError('FM validation unit IDs do not belong to the recorded val population')
    population = _mapping(dp.get('population_identity'), 'decoder population identity')
    _signature(population.get('train'))
    if validation:
        _signature(population.get('val'))
        if population['train'] == population['val']:
            raise ValueError('Decoder training and validation populations are identical')
    elif population.get('val') is not None:
        raise ValueError('Fixed arm decoder unexpectedly used internal validation')
    if fp.get('validation_selection') != ('pair-balanced gene objective' if validation else 'prespecified epoch'):
        raise ValueError('FM validation provenance differs from the selection policy')
    if dp.get('validation_selection') != ('minimum_internal_val_cell_huber' if validation else 'prespecified_epoch'):
        raise ValueError('Decoder validation provenance differs from the selection policy')
    if decoder_payload.get('validation_used_for_checkpoint_selection') is not validation:
        raise ValueError('Decoder checkpoint lacks matching boolean validation provenance')
    if 'best_gene_epoch' not in flow_payload:
        raise ValueError('FM checkpoint lacks best_gene_epoch provenance')
    if not validation:
        if flow_payload['best_gene_epoch'] is not None or any(
                str(col).startswith('val_') for frame in (fh, dh) for col in frame):
            raise ValueError('Fixed arm unexpectedly used internal validation')
    else:
        if fc['epochs'] > fm_budget or dc['epochs'] > decoder_budget:
            raise ValueError('Internal-val run exceeds the six-arm training budget')
        if (ff.get('status') != 'completed' or ff.get('epochs_completed') != len(fh)
                or ff.get('validation_used') is not True or df.get('epochs') != len(dh)
                or len(dh) != dc['epochs'] or df.get('validation_used_for_checkpoint_selection') is not True):
            raise ValueError('Internal-val selection requires completed matching training histories')
        delta = _finite(fc.get('gene_checkpoint_min_delta'), 'gene_checkpoint_min_delta')
        if delta < 0:
            raise ValueError('gene_checkpoint_min_delta must be nonnegative')
        for record, key in ((flow_payload, 'best_gene_epoch'), (ff, 'best_gene_epoch'),
                            (df, 'best_epoch')):
            _integer(record.get(key), key)
        if len(fh) < fc['epochs'] and (fc.get('disable_early_stopping') is not False
                or ff.get('stop_reason') != 'pair-balanced internal-validation patience'):
            raise ValueError('FM completion is shorter than its budget without recorded early stopping')
        best_fm, best_gene = _best_epoch(fh, 'val_pair_gene_objective', delta)
        best_decoder, best_cell = _best_epoch(dh, 'val_cell')
        if (fm_epoch != best_fm or flow_payload['best_gene_epoch'] != best_fm
                or ff.get('best_gene_epoch') != best_fm):
            raise ValueError('FM checkpoint is not the recorded best internal-validation gene epoch')
        if not math.isclose(_finite(flow_payload.get('best_gene_score'), 'best_gene_score'),
                            best_gene, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError('FM checkpoint best score differs from its run history')
        if decoder_epoch != best_decoder or df.get('best_epoch') != best_decoder:
            raise ValueError('Decoder checkpoint is not the recorded best internal-validation cell epoch')
        if 'selection_metric' in decoder_payload and not math.isclose(
                _finite(decoder_payload['selection_metric'], 'selection_metric'), best_cell,
                rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError('Decoder checkpoint best score differs from its run history')
    hashes = {path: sha256(path) for path in identities}
    if any(_stamp(path) != identity for path, identity in identities.items()):
        raise RuntimeError('Training files changed during selection; retry after publication completes')
    return dict(strategy=strategy, initialization=initialization,
                fm_checkpoint=str(fm), decoder_checkpoint=str(decoder),
                fm_epoch=fm_epoch, decoder_epoch=decoder_epoch,
                fm_sha256=hashes[fm], decoder_sha256=hashes[decoder], endpoint_finetuning_epochs=50,
                test_used_for_selection=False, decoder_provenance=decoder_binding,
                selection_evidence_sha256={str(path): digest for path, digest in hashes.items()
                                           if path not in (fm, decoder)})
