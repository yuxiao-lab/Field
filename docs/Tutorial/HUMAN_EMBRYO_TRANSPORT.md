# 3. U-FGW transport


Load the supplied OT caches, normalization parameters and whole-section coordinate frames, then match the cells in each training unit.

## 1. Prepare inputs

```python
from pathlib import Path
import pandas as pd
from IPython.display import SVG, display
from examples.human_embryo import workflow
from examples import workflow_plots as plots

reference_run = Path('../../resources/human_reference').resolve()
output_dir = Path('outputs/human_embryo').resolve()
model = 'scratch'
paths = workflow.execution_paths(reference_run, output_dir, model=model)
pairs = workflow.read_pairs(reference_run)
units = pd.read_csv(output_dir / model / 'units/active_units.csv', keep_default_na=False)
encoded = workflow.encoder_sections(reference_run, model=model)
```

## 2. Prepare transport inputs for training

```python
flow_dir = workflow.prepare_transport_for_run(
    reference_run, output_dir, units, model=model,
)
transport = pd.read_csv(flow_dir / 'fm_input_manifest.csv', keep_default_na=False)
print(transport.groupby('split').size())
pair = pairs.loc[pairs['split'].eq('train')].iloc[0]
ot_plot = plots.plot_transport(
    paths['flow_dir'], pair['pair_id'], output_dir / model / 'figures/transport.svg',
)
display(SVG(filename=str(ot_plot)))
```

<!-- notebook: runtime-figure -->
![U-FGW](examples/human_embryo/process/figures/04_ufgw_transport.svg)
