# 3. U-FGW transport

## 1. Prepare inputs

```python
from pathlib import Path
import pandas as pd
from IPython.display import SVG, display
from field.data_preprocessing import prepare_flow_manifest
from field.transport import TransportConfig
from examples import input_workflow as workflow
from examples import workflow_plots as plots
from examples.human_embryo import from_raw as human

resource_dir = Path('../../resources').resolve()
model = 'scratch'
output = Path('outputs/human_embryo').resolve() / model
config = human.settings()
sections = pd.read_csv(output / 'canonical/sections.csv', keep_default_na=False)
reviewed_pairs = pd.read_csv(output / 'reviewed/reviewed_pairs.csv', keep_default_na=False)
units = pd.read_csv(output / 'units/active_units.csv', keep_default_na=False)
encoded = pd.read_csv(output / 'encoded/sections_encoded.csv', keep_default_na=False)
prepared = output / 'prepared'
training_sections = pd.read_csv(prepared / 'sections_encoded.csv', keep_default_na=False)
```

## 2. Compute transport for training

```python
normalization, metadata = workflow.prepare_normalization(
    encoded, sections, output / 'normalization',
    pretrained=human.normalization_input(resource_dir, model),
)
transport = prepare_flow_manifest(
    units, reviewed_pairs, training_sections, output / 'flow',
    normalization_path=normalization, normalization_metadata=metadata,
    frame_policy='human_fixed_frames', frames_dir=output / 'preprocessing/frames',
    transport_config=TransportConfig(**config['transport']),
)
assert transport['training_ready']
workflow.bind_transport(prepared, output / 'flow', endpoint_root=output / 'endpoint_prepared')
scale_path = workflow.fit_stage_scales(reviewed_pairs, sections, output / 'stage_scale.json')
print(transport['counts_by_split'])
pair = reviewed_pairs.loc[reviewed_pairs['split'].eq('train')].iloc[0]
ot_plot = plots.plot_transport(output / 'flow', pair['pair_id'], output / 'figures/transport.svg')
display(SVG(filename=str(ot_plot)))
```

<!-- notebook: runtime-figure -->
![U-FGW](examples/human_embryo/process/figures/04_ufgw_transport.svg)
