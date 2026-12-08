# 1. Preprocessing and augmentation

[Default parameters](configs/human_embryo_modules.json)

## 1. Load pairs and sections

```python
from pathlib import Path
import anndata as ad
from IPython.display import SVG, display
from examples.human_embryo import workflow
from examples import workflow_plots as plots

resource_dir = Path('../../resources').resolve()
reference_run = Path('../../resources/human_reference').resolve()
output_dir = Path('outputs/human_embryo').resolve()
model = 'scratch'
pairs = workflow.read_pairs(reference_run)
pair = pairs.loc[pairs['split'].eq('train')].iloc[0]
raw_path = resource_dir / 'data/human_embryo' / (pair['source_sample'] + '.h5ad')
source_path = Path(pair['T1_h5ad'])
raw = ad.read_h5ad(raw_path, backed='r')
source = ad.read_h5ad(source_path, backed='r')
print('Raw / prepared T1 cells:', raw.n_obs, source.n_obs)
print('Pairs:', pairs['split'].value_counts().to_dict())
raw.file.close()
source.file.close()
```

The data comprise 42 training pairs, 9 validation pairs and 12 test pairs.

## 2. Build training units

```python
paths = workflow.execution_paths(reference_run, output_dir, model=model)
units = workflow.build_units_for_run(reference_run, output_dir, model=model)
figure_dir = output_dir / model / 'figures'
icpc_plot = plots.plot_icpc(pair, figure_dir / 'icpc.svg')
unit_plot = plots.plot_units(units, pair, figure_dir / 'training_units.svg')
print(units.groupby(['split', 'unit_level']).size())
display(SVG(filename=str(icpc_plot)))
display(SVG(filename=str(unit_plot)))
```

<!-- notebook: runtime-figure -->
![ICPC and training units](examples/human_embryo/process/figures/02_training_units.png)
