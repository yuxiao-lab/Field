"""Replay the established small-viewport mouse velocity figure from bundled data."""
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle, ConnectionPatch
import numpy as np


def plot_velocity_small_view(development, output_path):
    """Plot E11.8 and E12.1 using the saved v14 fine-grid viewport and arrows."""
    path = Path(output_path)
    if path.suffix.lower() not in ('.svg', '.png', '.pdf'):
        raise ValueError('Use an SVG, PNG or PDF output path')
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    layout = development['small_velocity_layout']
    arrows = development['small_velocity']
    arrows = arrows.loc[arrows['mode'].eq('fine_grid')]
    bounds_whole = np.asarray(layout['whole_bounds'])
    origin = development['trajectory']['origin']
    palette = development['palette']
    style = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
             'font.size': 8, 'svg.fonttype': 'none', 'pdf.fonttype': 42,
             'figure.facecolor': 'white', 'savefig.facecolor': 'white',
             'text.color': 'black', 'axes.titlecolor': 'black'}
    with mpl.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 205 / 25.4))
        fig.subplots_adjust(left=.025, right=.975, top=.94, bottom=.075,
                            wspace=.035, hspace=.14)
        for col, age in enumerate(layout['ages']):
            frame = next(f for f in development['frames'] if f['role'] == 'predicted' and np.isclose(f['age'], age))
            xy = frame['xy'].astype(float) - origin
            colors = np.array([to_rgba(palette[t]) for t in frame['labels']])
            colors[:, 3] = (.15 + .85 * frame['confidence'] ** 2) * .78
            crop = np.asarray(layout['zoom_bounds'][str(age)])
            for row, bounds in enumerate((bounds_whole, crop)):
                ax = axes[row, col]
                mask = ((xy[:, 0] >= bounds[0]) & (xy[:, 0] <= bounds[1]) &
                        (xy[:, 1] >= bounds[2]) & (xy[:, 1] <= bounds[3]))
                ids = np.flatnonzero(mask)
                ids = ids[np.argsort(colors[ids, 3], kind='stable')]
                ax.set_facecolor('#050709')
                dots = ax.scatter(*xy[ids].T, c=colors[ids], s=.95 if row == 0 else layout['zoom_point_area'],
                                  linewidths=0, rasterized=True, zorder=1)
                selected = arrows.loc[np.isclose(arrows.age, age) & arrows.panel.eq('whole' if row == 0 else 'zoom')]
                assert len(selected) > 0
                positions = selected[['x', 'y']].to_numpy()
                velocity = selected[['vx_per_day', 'vy_per_day']].to_numpy()
                assert np.isfinite(positions).all() and np.isfinite(velocity).all()
                q = ax.quiver(*positions.T, *velocity.T, color='white', alpha=.9 if row == 0 else .92,
                              angles='xy', scale_units='xy', scale=layout['whole_scale'] if row == 0 else layout['zoom_scale'],
                              units='inches', width=layout['whole_width_inches'] if row == 0 else layout['zoom_width_inches'],
                              headwidth=3.7 if row == 0 else 3.2, headlength=4.6 if row == 0 else 3.8,
                              headaxislength=4.2 if row == 0 else 3.3, pivot='mid' if row == 0 else 'tail',
                              minlength=1 if row == 0 else 0, zorder=4 if row == 0 else 3)
                if col == 0 and row == 0:
                    whole_q = q
                ax.set(xlim=bounds[:2], ylim=(bounds[3], bounds[2]), aspect='equal', xticks=[], yticks=[])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if row == 0:
                    ax.set_title(f'E{age:.1f} | n = {len(xy):,}', fontsize=10, pad=6)
                    ax.add_patch(Rectangle((crop[0], crop[2]), crop[1] - crop[0], crop[3] - crop[2],
                                           fill=False, edgecolor='white', linewidth=.6, linestyle=(0, (2, 1.5)), zorder=5))
                else:
                    padding = layout['padding'] * (crop[1] - crop[0])
                    ax.set(xlim=(crop[0] - padding, crop[1] + padding), ylim=(crop[3] + padding, crop[2] - padding))
                    clip = Rectangle((crop[0], crop[2]), crop[1] - crop[0], crop[3] - crop[2], transform=ax.transData)
                    dots.set_clip_path(clip)
                    q.set_clip_path(clip)
                    ax.set_box_aspect(1)
                    ax.set_title('Fine grid (1.5 units)', fontsize=8, pad=5)
                    fig.add_artist(ConnectionPatch(((crop[0] + crop[1]) / 2, crop[3]), (.5, 1.05),
                                                   coordsA='data', coordsB='axes fraction', axesA=axes[0, col], axesB=ax,
                                                   color='#444444', arrowstyle='->', linewidth=.8))
                    x, y = crop[0] + 1, crop[3] + padding * .8
                    ax.plot([x, x + 5], [y, y], color='white', linewidth=1.3, zorder=5)
                    ax.text(x + 2.5, y - .5, '5 coord. units', color='white', fontsize=6, ha='center', zorder=6,
                            bbox={'facecolor': '#050709', 'edgecolor': 'none', 'pad': 1})
        fig.suptitle('FM velocity', fontsize=12, x=.025, ha='left', y=.985)
        axes[1, 1].quiverkey(q, .86, .037, 50, 'Zoom: 50 coord. units / day', coordinates='figure',
                           labelpos='W', fontproperties={'size': 7}, color='#222222')
        axes[0, 0].quiverkey(whole_q, .46, .037, 50, 'Whole: 50 coord. units / day', coordinates='figure',
                           labelpos='W', fontproperties={'size': 7}, color='#222222')
        try:
            fig.savefig(path, dpi=110 if path.suffix.lower() == '.png' else 600)
        finally:
            plt.close(fig)
    if path.suffix.lower() == '.svg':
        ET.register_namespace('', 'http://www.w3.org/2000/svg')
        ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
        tree = ET.parse(path)
        root = tree.getroot()
        for key in ('width', 'height'):
            root.set(key, f"{float(root.get(key).removesuffix('pt')) * layout['display_scale']:g}pt")
        tree.write(path, encoding='utf-8', xml_declaration=True)
    return path
