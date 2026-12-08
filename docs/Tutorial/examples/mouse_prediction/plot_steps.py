"""Render tutorial figures from the supplied real-data plotting snapshots."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from matplotlib.patches import ConnectionPatch, Rectangle, PathPatch
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parent
STEPS = ('01_input', '02_qc', '03_embedding', '04_prediction', '05_markers', '06_scores', '07_sampling', '08_development', '09_velocity', '10_trajectories', '11_tissue_dynamics', '12_cell_numbers', '13_state_transitions', '14_gene_trajectories')
BLUE = '#356B91'
ORANGE = '#C87849'
GRAY = '#CCD3D7'
INK = '#273D49'
PALETTE = ['#7594B6', '#E2AA66', '#8EA779', '#AA8CA6', '#71ACAA', '#BD7772', '#AEA260', '#8C8AAB']


def _style():
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.titlesize':11,
                         'axes.labelsize':10, 'svg.fonttype':'none', 'pdf.fonttype':42,
                         'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.edgecolor':INK, 'text.color':INK, 'axes.labelcolor':INK,
                         'xtick.color':INK, 'ytick.color':INK})


def _spatial(ax, xy, title, colors=BLUE, size=1.3):
    ax.scatter(xy[:,0], xy[:,1], c=colors, s=size, linewidths=0, rasterized=True)
    ax.set_aspect('equal'); ax.invert_yaxis(); ax.set_axis_off(); ax.set_title(title,pad=8)


def _groups(labels):
    names, counts = np.unique(labels, return_counts=True)
    order = np.argsort(-counts)
    selected = names[order[:8]]
    mapping = dict(zip(selected, PALETTE))
    colors = np.asarray([mapping.get(x,'#D8DCDD') for x in labels])
    return names[order], counts[order], mapping, colors


def _footer(fig, text):
    fig.text(.02,.015,text,fontsize=8,color='#657781',va='bottom',gid='field_caption')


def _selected_markers():
    meta = json.loads((ROOT / 'source_data/metadata.json').read_text())
    selection = json.loads((ROOT / 'source_data/selection.json').read_text())
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(7.1, 3.3))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, .035],
                           left=.08, right=.88, top=.80, bottom=.045,
                           wspace=.12, hspace=.16)
    with np.load(ROOT / 'source_data/plot_arrays.npz', allow_pickle=False) as data:
        for row, gene in enumerate(selection['selected_markers']):
            gene_index = meta['markers'].index(gene)
            names = ('target', 'prediction')
            values = [data[f'{name}_markers'][:, gene_index] for name in names]
            vmax = max(float(np.quantile(np.concatenate(values), .99)), 1e-6)
            for col, (name, expression) in enumerate(zip(names, values)):
                ax = fig.add_subplot(grid[row, col])
                xy = data[f'{name}_xy']
                order = np.argsort(expression, kind='stable')
                dots = ax.scatter(xy[order, 0], xy[order, 1], c=expression[order],
                                  cmap='YlOrRd', vmin=0, vmax=vmax, s=1.8,
                                  linewidths=0, rasterized=True)
                ax.set_aspect('equal')
                ax.invert_yaxis()
                ax.set_axis_off()
                if row == 0:
                    label = 'Observed E12.5' if col == 0 else 'Predicted E12.5'
                    ax.set_title(f'{label}\nn = {len(xy):,}', fontsize=11, pad=10)
                if col == 0:
                    ax.text(-.11, .5, gene, transform=ax.transAxes,
                            rotation=90, ha='right', va='center', fontsize=12)
            bar = fig.colorbar(dots, cax=fig.add_subplot(grid[row, 2]))
            bar.ax.set_title('Expression', fontsize=8, pad=8)
            bar.ax.tick_params(labelsize=8)
            bar.outline.set_linewidth(.5)
    return fig


def plot_step(step_id, output_dir, *, clean=False, tissues=None):
    """Save one step as PNG and editable-text SVG and return both paths."""
    if step_id not in STEPS:
        raise ValueError(f'Unknown step: {step_id}')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    if step_id in STEPS[7:]:
        _style()
        return _plot_development(step_id, output_dir, clean=clean, tissues=tissues)
    data = np.load(ROOT/'source_data/plot_arrays.npz', allow_pickle=False)
    meta = json.loads((ROOT/'source_data/metadata.json').read_text())
    _style()
    names, counts, mapping, colors = _groups(data['qc_annotation'])

    if step_id == '01_input':
        fig, axes = plt.subplots(1,2,figsize=(9.2,4.1),gridspec_kw={'width_ratios':[1.15,1]})
        _,_,_,raw_colors = _groups(data['raw_annotation'])
        _spatial(axes[0],data['raw_xy'],'Observed T1 · E11.5 E1S4\n30,775 cells',raw_colors,1.6)
        raw_names,raw_counts,raw_mapping,_ = _groups(data['raw_annotation'])
        labels = list(raw_names[:8])+['Other tissues']
        values = list(raw_counts[:8])+[int(raw_counts[8:].sum())]
        axes[1].barh(np.arange(9),values,color=list(raw_mapping.values())+['#D8DCDD'],height=.7)
        axes[1].set_yticks(np.arange(9),labels,fontsize=9);axes[1].invert_yaxis()
        axes[1].set_xlabel('Observed cells');axes[1].set_title('Original tissue annotations')
        axes[1].grid(axis='x',alpha=.16);axes[1].set_axisbelow(True)
        fig.subplots_adjust(left=.03,right=.98,bottom=.17,top=.84,wspace=.65)
        _footer(fig,'All original points shown. Tissue labels describe the observed source; they are not required for prediction.')

    elif step_id == '02_qc':
        fig = plt.figure(figsize=(9.2,4.1));grid=fig.add_gridspec(1,3,width_ratios=[1.45,1,1])
        axes=[fig.add_subplot(grid[0,i]) for i in range(3)]
        kept=data['raw_qc_kept'];xy=data['raw_xy']
        _spatial(axes[0],xy[kept],'T1-only quality control\n113 cells removed',GRAY,1.5)
        axes[0].scatter(xy[~kept,0],xy[~kept,1],s=13,c=ORANGE,linewidths=0,zorder=4)
        axes[0].legend(handles=[Line2D([],[],marker='o',ls='',color=GRAY,label='Retained'),Line2D([],[],marker='o',ls='',color=ORANGE,label='Removed')],loc='lower center',bbox_to_anchor=(.5,-.11),ncol=2,frameon=False,fontsize=8)
        for ax,index,title in zip(axes[1:],[0,1],['Cells','Genes']):
            vals=[meta['shapes']['raw'][index],meta['shapes']['qc'][index]]
            ax.bar(['Before','After'],vals,color=[GRAY,BLUE],width=.6)
            for x,v in enumerate(vals):ax.text(x,v*1.025,f'{v:,}',ha='center',fontsize=10)
            ax.set_ylim(0,max(vals)*1.2);ax.set_title(title);ax.ticklabel_format(style='plain',axis='y')
        fig.subplots_adjust(left=.04,right=.98,top=.83,bottom=.2,wspace=.5)
        _footer(fig,'One cell pass (≥60 detected genes), then one gene pass (≥60 retained cells). Counts and XY remain unchanged.')

    elif step_id == '03_embedding':
        fig,axes=plt.subplots(1,2,figsize=(9.2,4.3),gridspec_kw={'width_ratios':[1.1,1]})
        xy=data['embedding_pca'];variance=data['embedding_pca_explained']*100
        axes[0].scatter(xy[:,0],xy[:,1],c=colors,s=2,linewidths=0,rasterized=True)
        axes[0].set_xlabel(f'PC1 ({variance[0]:.1f}%)');axes[0].set_ylabel(f'PC2 ({variance[1]:.1f}%)')
        axes[0].set_title('Frozen Nicheformer\n30,662 cells × 512 latent dimensions')
        heat=axes[1].imshow(data['embedding_first20x32'],aspect='auto',cmap='RdBu_r',interpolation='nearest')
        axes[1].set_xlabel('Latent dimensions 1–32');axes[1].set_ylabel('Source cells 1–20')
        axes[1].set_xticks([0,15,31],['1','16','32']);axes[1].set_yticks([0,9,19],['1','10','20'])
        axes[1].set_title('A small view of the saved matrix')
        fig.colorbar(heat,ax=axes[1],fraction=.045,pad=.025,label='Embedding value')
        fig.subplots_adjust(left=.08,right=.96,top=.82,bottom=.2,wspace=.4)
        _footer(fig,'PCA is for display only; the model receives all 512 dimensions. Source cell IDs, order and XY match the cache.')

    elif step_id == '04_prediction':
        fig,axes=plt.subplots(1,3,figsize=(10.5,4.4))
        for ax,name,label,c in zip(axes,['qc','prediction','target'],['Input T1 · E11.5','Predicted T2 · E12.5','Observed T2 · E12.5'],[BLUE,ORANGE,'#525E65']):
            _spatial(ax,data[name+'_xy'],label+f"\nn = {meta['shapes'][name][0]:,}",c,1.4)
        fig.subplots_adjust(left=.02,right=.98,top=.84,bottom=.16,wspace=.12)
        _footer(fig,'Saved full-model output. Native coordinates with independent views; observed T2 is used only for comparison/evaluation.')

    elif step_id == '05_markers':
        fig = _selected_markers()

    elif step_id == '06_scores':
        fig,axes=plt.subplots(1,2,figsize=(10.2,3.8),gridspec_kw={'width_ratios':[5.5,1]})
        scores=meta['evaluation']['scores'];keys=list(scores);values=list(scores.values())
        axes[0].bar(np.arange(9),values,color=[BLUE]*4+['#71ACAA']*4+[ORANGE],width=.68)
        axes[0].set_xticks(np.arange(9),keys,rotation=35,ha='right');axes[0].set_ylim(0,1.08)
        axes[0].set_ylabel('Score (0–1)');axes[0].set_title('Nine metrics · saved full-model evaluation')
        axes[0].grid(axis='y',alpha=.18);axes[0].set_axisbelow(True)
        for i,v in enumerate(values):axes[0].text(i,v+.025,f'{v:.2f}',ha='center',fontsize=8)
        overall=meta['evaluation']['overall'];axes[1].bar([0],[overall],color=ORANGE,width=.6)
        axes[1].set_xticks([0],['Overall']);axes[1].set_ylim(0,108);axes[1].set_ylabel('Total (0–100)')
        axes[1].text(0,overall+3,f'{overall:.2f}',ha='center',fontsize=11);axes[1].set_title('4 : 4 : 2')
        fig.subplots_adjust(left=.07,right=.97,top=.82,bottom=.25,wspace=.42)
        _footer(fig,'Stored exploratory protocol: expression/spatial/count = 0.4/0.4/0.2. This tutorial redraws the completed evaluation.')

    elif step_id == '07_sampling':
        fig,axes=plt.subplots(1,2,figsize=(9.2,4.2),gridspec_kw={'width_ratios':[1.1,1]})
        clones=data['source_clone_count'];xy=data['qc_xy'];order=np.argsort(clones)
        p=axes[0].scatter(xy[order,0],xy[order,1],c=clones[order],s=2,linewidths=0,cmap='YlOrBr',rasterized=True)
        axes[0].set_aspect('equal');axes[0].invert_yaxis();axes[0].set_axis_off()
        axes[0].set_title('Resampled outputs per source cell')
        fig.colorbar(p,ax=axes[0],fraction=.035,pad=.02,label='Number of outputs')
        n=np.bincount(clones);axes[1].bar(np.arange(len(n)),n,color=BLUE,width=.75)
        axes[1].set_xlabel('Outputs sharing the same source parent');axes[1].set_ylabel('Source cells')
        axes[1].set_title('30,662 inputs → 53,789 outputs')
        axes[1].set_xticks(np.arange(0,len(n),max(1,len(n)//8)))
        axes[1].grid(axis='y',alpha=.18);axes[1].set_axisbelow(True)
        fig.subplots_adjust(left=.04,right=.98,top=.82,bottom=.2,wspace=.5)
        _footer(fig,'Each predicted cell shares one source-parent index across XY and molecular state. Resampling does not establish biological lineage.')

    data.close()
    return _save(fig, step_id, output_dir, clean=clean)



def _save(fig, step, output_dir, *, clean=False):
    """Export the same figure as a PNG preview and editable-text SVG."""
    if clean:
        from field.visualization.development import _presentation
        _presentation(fig, False, False)
    paths = {kind: Path(output_dir) / f'{step}.{kind}' for kind in ('png', 'svg')}
    for path in paths.values():
        fig.savefig(path, dpi=180, facecolor='white', bbox_inches='tight', pad_inches=.12)
    plt.close(fig)
    return paths


def _plot_development(step, output_dir, *, clean=False, tissues=None):
    """Replay original plates or call the packaged original plotting functions."""
    from field.visualization import (
        plot_spatial_velocity, plot_cell_trajectories, plot_cell_number_trajectories,
        plot_state_transitions, plot_gene_expression_trajectories,
    )
    import importlib.util
    import shutil
    spec = importlib.util.spec_from_file_location('mouse_plot_data', ROOT / 'workflow.py')
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    paths = {ext: Path(output_dir) / f'{step}.{ext}' for ext in ('png', 'svg')}
    if step == '09_velocity' and clean:
        spec = importlib.util.spec_from_file_location('mouse_velocity_small', ROOT / 'velocity_small_view.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        data = loader.load_downstream()
        for path in paths.values():
            module.plot_velocity_small_view(data, path)
        return paths
    if step in ('08_development', '11_tissue_dynamics'):
        if clean:
            spec = importlib.util.spec_from_file_location('mouse_display_variants', ROOT / 'display_variants.py')
            variants = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(variants)
            return variants.clean_original_plate(ROOT, step, output_dir, tissues=tissues)
        for ext, path in paths.items():
            if path.exists(): raise FileExistsError(path)
            shutil.copy2(ROOT / 'source_data/original_plates' / f'{step}.{ext}', path)
        return paths
    data = loader.load_downstream()
    functions = {
        '09_velocity': (plot_spatial_velocity, (data['frames'], data['trajectory'], data['velocity']), {'palette': data['palette']}),
        '10_trajectories': (plot_cell_trajectories, (data['frames'], data['trajectory']), {'palette': data['palette']}),
        '12_cell_numbers': (plot_cell_number_trajectories, (data['counts'],), {'palette': data['palette']}),
        '13_state_transitions': (plot_state_transitions, (data['nodes'], data['edges']), {'palette': data['state_palette']}),
        '14_gene_trajectories': (plot_gene_expression_trajectories, (data['expression'],), {}),
    }
    function, args, kwargs = functions[step]
    if clean:
        kwargs.update(show_notes=False, show_panel_labels=False)
        if step == '12_cell_numbers': kwargs['groups'] = [list(tissues or ('Dermomyotome',))]
        if step == '13_state_transitions': kwargs['origins'] = ['Dermomyotome']
    for path in paths.values(): function(*args, path, **kwargs)
    return paths


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step',choices=STEPS)
    parser.add_argument('--clean', action='store_true', help='Hide notes and panel labels')
    parser.add_argument('--tissues', nargs='+', help='Tissues shown in the spatial-distribution and count panels')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'figures')
    args=parser.parse_args()
    for step in [args.step] if args.step else STEPS:
        print(plot_step(step,args.output_dir,clean=args.clean,tissues=args.tissues))


if __name__=='__main__':
    main()
