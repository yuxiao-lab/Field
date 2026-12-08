# 4. Model training


Select flow-matching and decoder checkpoints using the internal validation set, then fine-tune endpoint expression. Use `scratch` to train from scratch or `transfer` to initialize from the pretrained mouse model.

## 1. Flow matching and decoder

```python
from pathlib import Path
import json
from IPython.display import SVG, display
from field.training import (
    train_fm, train_decoder, select_training_checkpoints,
    PreparedEndpointStore, train_endpoint_finetuning,
)
from examples.human_embryo import workflow
from examples import workflow_plots as plots

reference_run = Path('../../resources/human_reference').resolve()
resource_dir = Path('../../resources').resolve()
output_dir = Path('outputs/human_embryo').resolve()
model = 'scratch'
paths = workflow.execution_paths(reference_run, output_dir, model=model)
# Builds verified mmap views under output_dir on the first run.
arguments = workflow.training_arguments(
    reference_run, output_dir, model=model, resource_dir=resource_dir,
)
fm_result = train_fm(
    paths['flow_dir'], paths['fm_dir'], arguments['fm_config'],
    pretrained_checkpoint=arguments['pretrained_fm'], **arguments['common'],
)
decoder_result = train_decoder(
    paths['prepared_root'], paths['decoder_dir'], arguments['decoder_config'],
    gene_panel=arguments['gene_panel'], statistics_path=arguments['statistics_path'],
    pretrained_checkpoint=arguments['pretrained_decoder'],
)
selected = select_training_checkpoints(paths['fm_dir'], paths['decoder_dir'], 'internal_val')
print('Selected FM / decoder:', selected['fm_epoch'], selected['decoder_epoch'])
```

## 2. Endpoint expression fine-tuning

```python
endpoint_prepared = workflow.prepare_endpoint_inputs(reference_run, output_dir, model=model)
plan = json.loads((endpoint_prepared / 'PLAN.json').read_text())
store = PreparedEndpointStore(endpoint_prepared, plan, selected['decoder_checkpoint'])
endpoint_result = train_endpoint_finetuning(
    paths['flow_dir'], paths['endpoint_dir'],
    selected['fm_checkpoint'], selected['decoder_checkpoint'], store,
    arguments['endpoint_config'], **arguments['common'],
)
selection = dict(selected, flow_checkpoint=str(endpoint_result['last_checkpoint']))
paths['selection_file'].write_text(json.dumps(selection, indent=2, default=str))
training_plot = plots.plot_training(
    paths['fm_dir'].parent, selection, output_dir / model / 'figures/training.svg',
)
display(SVG(filename=str(training_plot)))
```

Fine-tuning updates only the molecular field; the decoder, spatial velocity field and growth field remain frozen.

<!-- notebook: runtime-figure -->
![Training and checkpoints](examples/human_embryo/summary/figures/02_training_and_checkpoints.png)
