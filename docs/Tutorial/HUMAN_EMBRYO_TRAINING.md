# 4. Model training

Select flow-matching and decoder checkpoints using the internal validation set, then fine-tune endpoint expression. Use `scratch` to train from scratch or `transfer` to initialize from the pretrained mouse model; use the same setting in all six modules.

## 1. Flow matching and decoder

```python
from pathlib import Path
import json
from IPython.display import SVG, display
from field.training import (
    train_fm, train_decoder, select_training_checkpoints,
    PreparedEndpointStore, train_endpoint_finetuning,
)
from examples.human_embryo import from_raw as human
from examples import workflow_plots as plots

resource_dir = Path('../../resources').resolve()
model = 'scratch'
output = Path('outputs/human_embryo').resolve() / model
prepared = output / 'prepared'
arguments = human.training_arguments(output, resource_dir, model)
fm_result = train_fm(
    output / 'flow', output / 'fm', arguments['fm_config'],
    pretrained_checkpoint=arguments['pretrained_fm'], **arguments['common'],
)
decoder_result = train_decoder(
    prepared, output / 'decoder', arguments['decoder_config'],
    gene_panel=prepared / 'resources/gene_panel.npy',
    statistics_path=prepared / 'decoder/train_gene_statistics.npz',
    pretrained_checkpoint=arguments['pretrained_decoder'],
)
selected = select_training_checkpoints(output / 'fm', output / 'decoder', 'internal_val')
print('Selected FM / decoder:', selected['fm_epoch'], selected['decoder_epoch'])
```

## 2. Endpoint expression fine-tuning

```python
endpoint_prepared = output / 'endpoint_prepared'
plan = json.loads((endpoint_prepared / 'PLAN.json').read_text())
store = PreparedEndpointStore(endpoint_prepared, plan, selected['decoder_checkpoint'])
endpoint_result = train_endpoint_finetuning(
    output / 'flow', output / 'endpoint',
    selected['fm_checkpoint'], selected['decoder_checkpoint'], store,
    arguments['endpoint_config'], **arguments['common'],
)
selection = dict(selected, flow_checkpoint=str(endpoint_result['last_checkpoint']))
(output / 'selected_model.json').write_text(json.dumps(selection, indent=2, default=str))
training_plot = plots.plot_training(output, selection, output / 'figures/training.svg')
display(SVG(filename=str(training_plot)))
```

Fine-tuning updates only the molecular field; the decoder, spatial velocity field and growth field remain frozen.

<!-- notebook: runtime-figure -->
![Training and checkpoints](examples/human_embryo/summary/figures/02_training_and_checkpoints.png)
