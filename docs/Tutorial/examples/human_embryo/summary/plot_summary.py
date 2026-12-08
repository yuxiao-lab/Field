#!/usr/bin/env python3
"""Plot the completed original scratch model and its documented training inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ARM = 'original_scratch_inner42'
METRICS = ['DES', 'DCS', 'MMDS', 'CSS', 'SDDS', 'ODS', 'TSRS', 'NFS', 'CNS']
BLUE, ORANGE, GRAY = '#466D93', '#C58B54', '#73808C'
DEFAULT_TABLES = Path(__file__).resolve().parent / 'source_data'
STYLE = {'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titlesize': 10,
         'axes.linewidth': .7, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
         'legend.frameon': False, 'savefig.bbox': None}


def read_table(path):
    return pd.read_csv(path, float_precision='round_trip')


def extract_source_tables(source_root, tables_root):
    """Extract compact plotting tables from a completed server experiment."""
    source, tables = Path(source_root), Path(tables_root)
    tables.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(source / '02_manifests/pair_manifest.csv')
    pairs[['pair_id', 'transition', 'inner_split']].to_csv(tables / 'pair_splits.csv', index=False)
    counts = pairs.inner_split.value_counts().reindex(['train', 'val', 'test'], fill_value=0)
    pd.DataFrame({'split': counts.index, 'pair_count': counts.values}).to_csv(tables / 'split_counts.csv', index=False)
    report = json.loads((source / '10_ot_auto_filter/FULL_FILTER_REPORT.json').read_text())
    group = report['groups']['scratch_inner42']
    pd.DataFrame([
        {'split': split, 'candidate_units': group['counts_by_split'][split]['input'],
         'retained_units': group['counts_by_split'][split]['kept'],
         'numerical_exclusions': group['counts_by_split'][split]['numerical_excluded']}
        for split in ['train', 'val']
    ]).to_csv(tables / 'valid_unit_counts.csv', index=False)
    root = source / '11_training_inner2/groups/scratch_inner42'
    fields = {
        'fm': ('metrics.csv', ['epoch', 'train_pair_gene_objective', 'val_pair_gene_objective']),
        'decoder': ('decoder_train_log.csv', ['epoch', 'train_cell', 'val_cell']),
        'endpoint': ('history.csv', ['epoch', 'split', 'total']),
    }
    lengths = {}
    for stage, (filename, columns) in fields.items():
        frame = pd.read_csv(root / stage / filename)[columns]
        frame.to_csv(tables / f'{stage}_training_curves.csv', index=False)
        lengths[stage] = len(frame)
    complete = {stage: json.loads((root / stage / 'COMPLETE.json').read_text()) for stage in fields}
    frame = pd.read_csv(source / '17_independent_test_completed_20261204/summary/per_pair_nine_metrics.csv')
    frame = frame.loc[frame.arm.eq(ARM)].sort_values('pair_index').reset_index(drop=True)
    frame[['arm', 'pair_index', 'pair_id', *METRICS, 'Overall', 'n_prediction', 'n_target']].to_csv(
        tables / 'test12_nine_metrics.csv', index=False)
    frame[METRICS + ['Overall']].agg(['mean', 'std']).T.rename_axis('metric').reset_index().to_csv(
        tables / 'test12_mean_sd.csv', index=False)
    manifest = {'source_root': str(source.resolve()), 'arm': ARM,
                'selected_epochs': {'fm': complete['fm']['best_gene_epoch'],
                                    'decoder': complete['decoder']['best_epoch'],
                                    'endpoint': complete['endpoint']['epochs']},
                'training_rows': lengths,
                'evaluation': {'arm': ARM, 'pairs': len(frame),
                               'overall_mean': frame.Overall.mean(),
                               'overall_sample_sd': frame.Overall.std(ddof=1)}}
    (tables / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return tables


def export(fig, destination, stem):
    """Export one figure with editable vector text and a tutorial preview."""
    for suffix in ['svg', 'pdf', 'png']:
        fig.savefig(destination / f'{stem}.{suffix}', dpi=220, facecolor='white')
    plt.close(fig)


def clean_axis(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#E3E7EB', linewidth=.6)
    ax.set_axisbelow(True)


def plot_inputs(source, output, records):
    pairs = read_table(source / 'pair_splits.csv')
    if pairs.pair_id.duplicated().any():
        raise ValueError('Pair identities must be unique')
    splits = ['train', 'val', 'test']
    counts = pairs.inner_split.value_counts().reindex(splits, fill_value=0)
    if counts.to_dict() != {'train': 42, 'val': 9, 'test': 12}:
        raise ValueError(f'Unexpected split: {counts.to_dict()}')
    split_data = read_table(source / 'split_counts.csv')
    if split_data.set_index('split').pair_count.to_dict() != counts.to_dict():
        raise ValueError('Pair split and count tables disagree')
    unit_data = read_table(source / 'valid_unit_counts.csv').set_index('split').loc[['train', 'val']].reset_index()
    if not (unit_data.candidate_units - unit_data.retained_units == unit_data.numerical_exclusions).all():
        raise ValueError('Retained and excluded unit counts disagree')
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.4))
    fig.subplots_adjust(left=.09, right=.98, bottom=.26, top=.78, wspace=.38)
    fig.suptitle('Human embryo | data split and retained training units', x=.5, y=.98, fontsize=12)
    for ax in axes:
        clean_axis(ax)
    bars = axes[0].bar(['Train', 'Validation', 'Test'], counts, color=[BLUE, ORANGE, GRAY], width=.62)
    axes[0].bar_label(bars, padding=5, fontsize=11)
    axes[0].set(ylabel='Number of pairs', ylim=(0, 50), title='Pair-level split')
    bars = axes[1].bar(['Train', 'Validation'], unit_data.retained_units, color=[BLUE, ORANGE], width=.55)
    axes[1].bar_label(bars, labels=[f'{x:,}' for x in unit_data.retained_units], padding=5, fontsize=11)
    axes[1].set(ylabel='Number of valid units', ylim=(0, 3450), title='Training units')
    export(fig, output, '01_split_and_valid_units')
    records['split'] = split_data.to_dict('records')
    records['units'] = unit_data.to_dict('records')


def plot_training(source, output, records):
    fm = read_table(source / 'fm_training_curves.csv')
    decoder = read_table(source / 'decoder_training_curves.csv')
    endpoint = read_table(source / 'endpoint_training_curves.csv')
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest['arm'] != ARM:
        raise ValueError('Training tables must describe the original scratch model')
    selected = [manifest['selected_epochs'][name] for name in ['fm', 'decoder', 'endpoint']]
    settings = [
        ('FM', fm.epoch, fm.train_pair_gene_objective, fm.val_pair_gene_objective, 'Pair-balanced gene objective'),
        ('Decoder', decoder.epoch, decoder.train_cell, decoder.val_cell, 'Cell expression loss'),
    ]
    ep = endpoint.pivot(index='epoch', columns='split', values='total').sort_index()
    settings.append(('Endpoint fine-tuning', ep.index, ep['train'], ep['val'], 'Total objective'))
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4))
    fig.subplots_adjust(left=.07, right=.98, bottom=.23, top=.76, wspace=.42)
    fig.suptitle('Human embryo | training and checkpoint selection', x=.5, y=.98, fontsize=12)
    for i, (ax, (name, epochs, train, val, ylabel), chosen) in enumerate(zip(axes, settings, selected)):
        clean_axis(ax)
        ax.plot(epochs, train, color=BLUE, lw=1.6, label='Train')
        ax.plot(epochs, val, color=ORANGE, lw=1.6, label='Validation')
        ax.axvline(chosen, color='#515D67', lw=1, ls=(0, (3, 2)), label='Selected checkpoint')
        ax.set(xlabel='Epoch', ylabel=ylabel, title=name, xlim=(1, max(epochs)))
        ax.text(.98, .94, f'Epoch {chosen}', transform=ax.transAxes, ha='right', va='top', fontsize=8.5,
                bbox={'facecolor': 'white', 'alpha': .85, 'edgecolor': 'none', 'pad': 2})
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .91), ncol=3, fontsize=8.5)
    export(fig, output, '02_training_and_checkpoints')
    records['selected_epochs'] = dict(zip(['fm', 'decoder', 'endpoint'], selected))
    records['training_rows'] = {'fm': len(fm), 'decoder': len(decoder), 'endpoint': len(endpoint)}


def plot_scores(source, output, records):
    frame = read_table(source / 'test12_nine_metrics.csv')
    if not frame.arm.eq(ARM).all():
        raise ValueError('Score tables must contain only the original scratch model')
    frame = frame.sort_values('pair_index').reset_index(drop=True)
    if len(frame) != 12 or frame.pair_id.nunique() != 12:
        raise ValueError('Expected all 12 unique independent test pairs')
    if not np.isfinite(frame[METRICS + ['Overall']].to_numpy()).all():
        raise ValueError('All displayed scores must be finite')
    if not frame[METRICS].apply(lambda x: x.between(0, 1).all()).all() or not frame.Overall.between(0, 100).all():
        raise ValueError('Scores are outside documented ranges')
    labels = [x.replace('__', ' → ').replace('CS', '') for x in frame.pair_id]
    fig = plt.figure(figsize=(11.8, 6.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[9, .22, 3], left=.285, right=.98, bottom=.16, top=.84, wspace=.16)
    ax, color_ax, total_ax = [fig.add_subplot(gs[0, i]) for i in range(3)]
    im = ax.imshow(frame[METRICS].to_numpy(), vmin=0, vmax=1, cmap='YlGnBu', aspect='auto')
    ax.set(xticks=range(9), xticklabels=METRICS, yticks=range(12), yticklabels=labels,
           title='Nine metric scores (0–1)')
    ax.tick_params(axis='both', length=0, labelsize=8)
    ax.tick_params(axis='x', pad=7)
    ax.set_xticks(np.arange(-.5, 9, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 12, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=.9)
    ax.tick_params(which='minor', bottom=False, left=False)
    for side in ax.spines.values():
        side.set_visible(False)
    for row in range(12):
        for col, metric in enumerate(METRICS):
            value = frame.loc[row, metric]
            ax.text(col, row, f'{value:.2f}', ha='center', va='center', fontsize=7.5,
                    color='white' if value >= .62 else '#1D2933')
    cb = fig.colorbar(im, cax=color_ax)
    cb.set_ticks([0, .5, 1])
    cb.ax.tick_params(labelsize=8)
    bars = total_ax.barh(range(12), frame.Overall, color=BLUE, height=.65)
    total_ax.set(ylim=(11.5, -.5), xlim=(0, 100), yticks=[], xlabel='Overall (0–100)', title='Total score')
    total_ax.bar_label(bars, labels=[f'{x:.2f}' for x in frame.Overall], padding=3, fontsize=8)
    total_ax.spines[['top', 'right', 'left']].set_visible(False)
    total_ax.set_xticks([0, 50, 100])
    total_ax.grid(axis='x', color='#E3E7EB', linewidth=.6)
    total_ax.set_axisbelow(True)
    fig.suptitle('Human embryo | prediction scores', x=.55, y=.97, fontsize=13)
    mean, sd = frame.Overall.mean(), frame.Overall.std(ddof=1)
    export(fig, output, '03_test12_nine_metrics_and_overall')
    records['evaluation'] = {'arm': ARM, 'pairs': len(frame), 'overall_mean': mean, 'overall_sample_sd': sd}


PLOTTERS = {'01_split_and_valid_units': plot_inputs,
            '02_training_and_checkpoints': plot_training,
            '03_test12_nine_metrics_and_overall': plot_scores}


def plot_step(step_id, output_dir, *, tables_root=None):
    """Render one named tutorial step from portable tables and return its files."""
    if step_id not in PLOTTERS:
        raise ValueError(f'Unknown summary step: {step_id}')
    source = Path(tables_root) if tables_root is not None else DEFAULT_TABLES
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        PLOTTERS[step_id](source, output, {})
    return {suffix: output / f'{step_id}.{suffix}' for suffix in ['svg', 'png', 'pdf']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--tables-root', type=Path, default=DEFAULT_TABLES,
                        help='Portable CSV and manifest directory (default: beside this script).')
    inputs.add_argument('--source-root', type=Path,
                        help='Explicit server experiment root; extract tables before plotting.')
    parser.add_argument('--output-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--step', choices=['all', *PLOTTERS], default='all')
    args = parser.parse_args()
    tables = extract_source_tables(args.source_root, args.output_root / 'source_data') if args.source_root else args.tables_root
    steps = list(PLOTTERS) if args.step == 'all' else [args.step]
    for step in steps:
        print({kind: str(path) for kind, path in plot_step(step, args.output_root / 'figures', tables_root=tables).items()})


if __name__ == '__main__':
    main()
