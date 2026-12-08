"""Evaluate predictions against frozen truth without fitting on model outputs."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from numbers import Real

import numpy as np

from ..common.io import dump_json
from . import _engine as engine, _metrics as metrics
from .reference import EvaluationReference, _open_adata, _read, _retained_nfs_raw, _validate_reference
from .scoring import load_protocol, score_nine_metrics, _validate_calibration


def _cell_identity(names):
    """Hash the complete ordered cell identifiers for sampling replay."""
    return hashlib.sha256(json.dumps(list(names), ensure_ascii=False).encode()).hexdigest()


def _save_evaluation(output, result, sample, *, overwrite):
    """Stage both result files and roll back this writer's files on publication failure."""
    output.parent.mkdir(parents=True, exist_ok=True)
    sampling = output.with_suffix('.sampling.npz')
    with tempfile.TemporaryDirectory(prefix='.' + output.name + '-', dir=output.parent) as temporary:
        root = Path(temporary)
        staged_json, staged_sample = root/'score.json', root/'sample.npz'
        dump_json(staged_json, result)
        np.savez(staged_sample, **sample)
        backups, published = {}, {}
        try:
            for index, (staged, destination) in enumerate(((staged_sample, sampling), (staged_json, output))):
                if overwrite:
                    backup = root/f'old_{index}'
                    try:
                        os.link(destination, backup)
                    except FileNotFoundError:
                        pass
                    else:
                        backups[destination] = backup
                    os.replace(staged, destination)
                else:
                    os.link(staged, destination)
                stat = destination.stat()
                published[destination] = (stat.st_dev, stat.st_ino)
        except BaseException:
            for destination, identity in reversed(list(published.items())):
                try:
                    stat = destination.stat()
                except FileNotFoundError:
                    continue
                if (stat.st_dev, stat.st_ino) != identity:
                    continue
                if destination in backups:
                    os.replace(backups[destination], destination)
                else:
                    destination.unlink()
            raise


def evaluate_prediction(prediction, reference: EvaluationReference, *, spatial_key='spatial',
                        model_label='Field', sampling_key=None, sampling_npz=None,
                        spatial_scale=1., spatial_offset=None, output_json=None, overwrite=False):
    """Compute nine scores against one truth reference without prediction QC or target alignment."""
    _validate_reference(reference)
    _validate_calibration(reference.floor, reference.ceiling)
    for name, value in (('spatial_key', spatial_key), ('model_label', model_label)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{name} must be a nonempty string')
    if sampling_key is not None and (not isinstance(sampling_key, str) or not sampling_key.strip()):
        raise ValueError('sampling_key must be a nonempty string')
    if not isinstance(overwrite, (bool, np.bool_)):
        raise ValueError('overwrite must be boolean')
    if (isinstance(spatial_scale, (bool, np.bool_)) or not isinstance(spatial_scale, Real)
            or not np.isfinite(spatial_scale) or spatial_scale <= 0):
        raise ValueError('spatial_scale must be finite and positive')
    offset = None if spatial_offset is None else np.asarray(spatial_offset)
    if offset is not None and (offset.shape != (2,) or offset.dtype.kind not in 'iuf' or not np.isfinite(offset).all()):
        raise ValueError('spatial_offset must contain two finite real coordinates')
    output = Path(output_json) if output_json is not None else None
    if output is not None and not overwrite and (output.exists() or output.with_suffix('.sampling.npz').exists()):
        raise FileExistsError(output)
    key = sampling_key or reference.sampling_key or reference.pair_key + 'prediction'
    draw_seed = engine.seed(key)
    saved = {}
    with _open_adata(prediction) as (adata, handle):
        n_prediction = adata.n_obs
        if n_prediction < 16:
            raise ValueError('At least 16 prediction cells are required for 15-neighbor NFS')
        all_ids = np.asarray(adata.obs_names, dtype=str)
        if len(np.unique(all_ids)) != n_prediction or any(not name.strip() for name in all_ids):
            raise ValueError('Prediction cell IDs must be unique and nonempty')
        identity = _cell_identity(all_ids)
        if sampling_npz is None:
            rows = engine.choose(n_prediction, reference.cell_cap, np.random.default_rng(draw_seed))
        else:
            with np.load(sampling_npz, allow_pickle=False) as z:
                saved = {name: z[name] for name in z.files}
            original = saved['rows']
            if not np.issubdtype(original.dtype, np.integer):
                raise ValueError('Sampling rows must be integers')
            rows = original.astype(np.int64)
            if (rows.ndim != 1 or len(rows) < 16 or len(rows) > reference.cell_cap
                    or rows.min() < 0 or rows.max() >= n_prediction or not np.all(np.diff(rows) > 0)):
                raise ValueError('Sampling rows must be sorted, unique, in range, and within cell cap')
            for id_key in ('prediction_cell_ids', 'cell_ids'):
                if id_key in saved and not np.array_equal(all_ids[rows], saved[id_key].astype(str)):
                    raise ValueError('Saved prediction sample cell IDs differ from supplied H5AD')
            if 'n_prediction_total' in saved:
                total = saved['n_prediction_total']
                if total.shape != () or total.dtype.kind not in 'iu' or int(total) != n_prediction:
                    raise ValueError('Saved sampling population differs from supplied H5AD')
            if 'prediction_cell_identity' in saved:
                if saved['prediction_cell_identity'].shape != () or str(saved['prediction_cell_identity']) != identity:
                    raise ValueError('Saved sampling full cell identity differs from supplied H5AD')
        x, xy, available, _ = _read(adata, handle, rows, reference.genes, spatial_key=spatial_key)
        ids = all_ids[rows]
    for name, expected in (('genes', reference.genes), ('available_genes', available)):
        if name in saved and not np.array_equal(saved[name], expected):
            raise ValueError(f'Saved sampling {name} differ from supplied prediction/reference')
    # Keep the original float32 arithmetic and source-defined physical frame.
    with np.errstate(over='ignore', invalid='ignore'):
        xy = xy * float(spatial_scale)
        if offset is not None:
            xy = (xy + offset).astype(np.float32)
    if not np.isfinite(xy).all():
        raise ValueError('Transformed spatial coordinates must remain finite')
    x[:, ~available] = reference.source_x.mean(axis=0)[~available]
    raw = engine.raw(metrics, x, xy, reference.target_x, reference.source_x,
        reference.main_anchor, reference.truth_up, reference.truth_down, available)
    raw['occupancy_dice'] = metrics.occupancy_dice_2d(xy, reference.target_xy, grid_size=64)
    raw['neighborhood_mmd'] = _retained_nfs_raw(x, xy, reference.nfs_anchor)
    result = score_nine_metrics(raw, reference.floor, reference.ceiling,
                               n_prediction=n_prediction, n_target=reference.n_target_total)
    result.update(model=model_label, pair_key=reference.pair_key,
        n_prediction_evaluated=len(rows), n_genes=len(reference.genes),
        gene_coverage=float(available.mean()), prediction_sampling_seed=draw_seed,
        prediction_sampling_key=key, reference_kind=reference.reference_kind,
        reference_provenance=reference.source_provenance,
        population_definition=reference.population_definition,
        retained_calibration_floor=reference.floor,
        retained_calibration_ceiling=reference.ceiling,
        ods_orientation_version=load_protocol()['ODS']['orientation_version'],
        prediction_used_for_reference_fitting=False)
    if output is not None:
        _save_evaluation(output, result, dict(rows=rows, prediction_cell_ids=ids,
            available_genes=available, genes=reference.genes, n_prediction_total=n_prediction,
            prediction_cell_identity=identity), overwrite=overwrite)
    return result
