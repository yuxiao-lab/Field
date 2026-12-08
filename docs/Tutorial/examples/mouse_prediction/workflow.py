"""Load the bundled mouse developmental plotting data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def load_downstream(source_dir=None):
    """Read stored spatial frames, parent identities and summary tables without inference."""
    root = Path(source_dir) if source_dir else Path(__file__).parent / 'source_data'
    records = json.loads((root / 'frames.json').read_text())
    frames = []
    for record in records:
        if record['role'] == 'predicted' and record['age'] not in [11.8, 12.1, 12.5]:
            continue
        with np.load(root / 'frames' / f"{record['key']}.npz", allow_pickle=False) as values:
            frame = dict(record, **{key: values[key] for key in values.files})
        frames.append(frame)
    with np.load(root / 'trajectory_data.npz', allow_pickle=False) as values:
        trajectory = {key: values[key] for key in values.files}
    small = root / 'velocity_small_view_20261207'
    return dict(frames=frames, trajectory=trajectory,
                small_velocity=pd.read_csv(small / 'arrows.csv'),
                small_velocity_layout=json.loads((small / 'layout.json').read_text()),
                palette=json.loads((root / 'palette.json').read_text()),
                state_palette=json.loads((root / 'state_palette.json').read_text()),
                velocity=pd.read_csv(root / 'velocity_grid.csv'),
                counts=pd.read_csv(root / 'cell_number_trajectories.csv'),
                nodes=pd.read_csv(root / 'state_node_counts.csv'),
                edges=pd.read_csv(root / 'state_transition_counts.csv'),
                expression=pd.read_csv(root / 'gene_expression_trajectories.csv'))
