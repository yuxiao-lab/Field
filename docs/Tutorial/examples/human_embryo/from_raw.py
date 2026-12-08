"""Human tutorial orchestration; all scientific operations use existing Field APIs."""
from pathlib import Path
import hashlib
import json

import pandas as pd
from examples import input_workflow


def settings():
    return json.loads((Path(__file__).resolve().parents[2] / 'configs/human_embryo_workflow.json').read_text())


def encoder_options(resource_dir, output=None):
    root = Path(resource_dir)
    defaults = json.loads((Path(__file__).resolve().parents[2] / 'configs/tutorial_human.json').read_text())
    options = dict(defaults['encoder'], model_dir=str(root / 'nicheformer'),
                   gtf_path=str(root / 'encoder/human/Homo_sapiens.GRCh38.115.gtf.gz'),
                   hgnc_path=str(root / 'encoder/human/hgnc_complete_set.txt'))
    if output is not None:
        options.update(technology_mean=str(Path(output) / 'encoder/technology_mean.npy'),
                       technology_mean_metadata=str(Path(output) / 'encoder/technology_mean.json'))
    return options


def membership_hash(ids):
    return hashlib.sha256(json.dumps(sorted(map(str, ids)), ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def match_recorded_decisions(reviews, recorded_csv, output_csv):
    """Map by stable cell membership, never by a potentially reused cluster number.

    Unmatched clusters remain blank for image review. Model-origin decisions keep
    their recorded attribution; they are not relabelled as human confirmations.
    """
    import h5py
    from anndata.io import read_elem
    destination = Path(output_csv)
    if destination.exists():
        raise FileExistsError(destination)
    recorded_csv = Path(recorded_csv)
    provenance = json.loads(recorded_csv.with_suffix('.provenance.json').read_text())
    if hashlib.sha256(recorded_csv.read_bytes()).hexdigest() != provenance['table_sha256']:
        raise ValueError('Recorded decision table differs from its provenance')
    saved = pd.read_csv(recorded_csv, keep_default_na=False)
    keys = ['pair_id', 'source_cells_sha256', 'target_cells_sha256']
    if saved.duplicated(keys).any():
        raise ValueError('Ambiguous recorded cluster memberships')
    lookup = saved.set_index(keys)
    rows = []
    for pair in reviews.itertuples(index=False):
        manifest = json.loads(Path(pair.review_manifest).read_text())
        tables = []
        for path in (pair.T1_h5ad, pair.T2_h5ad):
            with h5py.File(path, 'r') as handle:
                tables.append(read_elem(handle['obs']))
        for cluster in manifest['labels']:
            hashes = []
            for obs in tables:
                mask = obs.final_cluster.astype(str).eq(cluster) & obs.three_sample_filter_status.astype(str).eq('stable')
                hashes.append(membership_hash(obs.index[mask]))
            key = (pair.pair_id, *hashes)
            item = dict(pair_id=pair.pair_id, cluster_id=cluster, training_label='', reviewer='',
                        exclude_single=False, recorded_cluster_id='', match_status='review_required')
            if key in lookup.index:
                previous = lookup.loc[key]
                item.update(training_label=previous.training_label, reviewer=previous.reviewer,
                            exclude_single=bool(previous.exclude_single),
                            recorded_cluster_id=previous.cluster_id, match_status='identical_membership')
            rows.append(item)
    table = pd.DataFrame(rows)
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    return table


def build_units(reviewed_pairs, decisions_csv, output, **options):
    """Exclude only explicitly reviewed standalone single units, retaining grid/whole cells."""
    decisions = pd.read_csv(decisions_csv, keep_default_na=False)
    if not decisions.training_label.isin(['label1', 'label2']).all():
        raise ValueError('Complete cluster review before building units')
    flags = decisions.exclude_single.astype(str).str.lower()
    if not flags.isin(['true', 'false']).all():
        raise ValueError('exclude_single must contain True or False')
    excluded = set(decisions.loc[flags.eq('true')].apply(
        lambda r: r.pair_id + '::single::' + r.cluster_id, axis=1))
    units = input_workflow.build_units(reviewed_pairs, output, **options)
    mask = units.unit_id.isin(excluded)
    if not units.loc[mask, 'unit_level'].eq('single').all():
        raise ValueError('Exclusions must apply to standalone single units')
    units.loc[mask].to_csv(Path(output) / 'excluded_single_units.csv', index=False)
    active = units.loc[~mask].copy()
    active.to_csv(Path(output) / 'active_units.csv', index=False)
    return active


def training_arguments(output, resource_dir, model):
    from field.training import FMTrainingConfig, DecoderTrainingConfig, EndpointFinetuningConfig
    config = settings()
    if model not in config['training']:
        raise ValueError("model must be 'scratch' or 'transfer'")
    output, resource_dir = Path(output), Path(resource_dir)
    defaults = config['training'][model]
    pretrained = model == 'transfer'
    return dict(fm_config=FMTrainingConfig(**defaults['fm']),
                decoder_config=DecoderTrainingConfig(**defaults['decoder']),
                endpoint_config=EndpointFinetuningConfig(**defaults['endpoint']),
                pretrained_fm=resource_dir / 'model/selected_flow.pt' if pretrained else None,
                pretrained_decoder=resource_dir / 'model/full_decoder.pt' if pretrained else None,
                common=dict(stage_order=config['stage_order'], stage_time_map=config['stage_time_map'],
                            normalization_path=output / 'flow/normalization.npz', frames_dir=output / 'flow/frames'))


def normalization_input(resource_dir, model):
    """Scratch fits train-only moments; transfer uses the parent mouse moments."""
    if model not in ('scratch', 'transfer'):
        raise ValueError("model must be 'scratch' or 'transfer'")
    return Path(resource_dir) / 'model/normalization.npz' if model == 'transfer' else None
