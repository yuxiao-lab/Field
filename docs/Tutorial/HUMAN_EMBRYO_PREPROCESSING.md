# 1. Preprocessing and augmentation

[Default parameters](configs/human_embryo_workflow.json)

Run the six modules in order from `docs/Tutorial`. Place the public H5AD sections in `resources/data/human_embryo`. The supplied manifest defines 42 training, 9 validation and 12 test pairs. Each module reads the outputs of the preceding module.

## 1. Load pairs and sections

Use the **Python (Field ICPC)** kernel for preprocessing.

```python
from pathlib import Path
import json
import anndata as ad
import pandas as pd
from IPython.display import SVG, display
from examples import input_workflow as workflow
from examples import workflow_plots as plots
from examples.human_embryo import from_raw as human

resource_dir = Path('../../resources').resolve()
model = 'scratch'
output = Path('outputs/human_embryo').resolve() / model
figure_dir = output / 'figures'
config = human.settings()
defaults = json.loads(Path('configs/tutorial_human.json').read_text())
pairs = workflow.read_input_pairs(resource_dir / 'human_embryo/pair_manifest.csv', resource_dir)
pair = pairs.loc[pairs['split'].eq('train')].iloc[0]
source = ad.read_h5ad(pair['source_h5ad'], backed='r')
print('T1:', source.shape, '| pairs:', pairs['split'].value_counts().to_dict())
source.file.close()
```

## 2. QC and ICPC

```python
sections = workflow.prepare_sections(
    pairs, resource_dir / 'human_embryo/orientation.json', output / 'preprocessing',
    qc=defaults['qc'],
)
reviews = workflow.preprocess_pairs(
    pairs, sections, output / 'icpc', icpc_options=config['icpc'],
    cleanup_options=config['cleanup'], cluster_key='final_cluster',
)
decisions_file = output / 'cluster_decisions.csv'
decisions = human.match_recorded_decisions(
    reviews, resource_dir / 'human_embryo/label_decisions.csv', decisions_file,
)
print(decisions['match_status'].value_counts())
display(decisions.loc[decisions['training_label'].eq('')])
```

Recorded decisions are matched by the stable cell members in both sections. If any rows are blank, inspect their images in `icpc/<pair_id>/review/` and fill `training_label` and `reviewer` in `cluster_decisions.csv` before continuing. Use `label1` for accepted single units and `label2` otherwise.

```python
reviewed_pairs = workflow.apply_manual_review(
    reviews, decisions_file, output / 'reviewed', cluster_key='final_cluster',
)
sections = workflow.canonical_sections(reviewed_pairs, sections, output / 'canonical')
icpc_plot = plots.plot_icpc(reviewed_pairs.iloc[0], figure_dir / 'icpc.svg')
display(SVG(filename=str(icpc_plot)))
```

## 3. Build training units

```python
units = human.build_units(
    reviewed_pairs, decisions_file, output / 'units', **config['units'],
)
print(units.groupby(['split', 'unit_level']).size())
unit_plot = plots.plot_units(units, reviewed_pairs.iloc[0], figure_dir / 'training_units.svg')
display(SVG(filename=str(unit_plot)))
```

The figures shown on these pages are from the completed reference experiment. Running the code creates new results under `outputs/human_embryo`; numerical results may differ after recomputing ICPC and OT.

<!-- notebook: runtime-figure -->
![ICPC and training units](examples/human_embryo/process/figures/02_training_units.png)
