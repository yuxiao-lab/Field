# 2. Encoding

## 1. Encode the prepared sections

Switch to the **Python (Field)** kernel. Keep the same `model` setting across all modules. The technology mean is fitted using training sections; Nicheformer weights remain fixed.

```python
from pathlib import Path
import pandas as pd
from IPython.display import SVG, display
from examples import input_workflow as workflow
from examples import workflow_plots as plots
from examples.human_embryo import from_raw as human

resource_dir = Path('../../resources').resolve()
model = 'scratch'
output = Path('outputs/human_embryo').resolve() / model
sections = pd.read_csv(output / 'canonical/sections.csv', keep_default_na=False)
reviewed_pairs = pd.read_csv(output / 'reviewed/reviewed_pairs.csv', keep_default_na=False)
encoder = human.encoder_options(resource_dir)
mean_paths = workflow.prepare_encoder_mean(sections, output / 'encoder', encoder)
encoder.update(mean_paths)
encoded = workflow.encode_sections(sections, output / 'encoded', encoder)
prepared = workflow.prepare_training_resources(
    reviewed_pairs, sections, encoded, output / 'prepared', count_layer='counts',
)
print(encoded[['sample_id', 'split']])
```

## 2. Visualize molecular states

```python
pair = reviewed_pairs.loc[reviewed_pairs['split'].eq('train')].iloc[0]
embedding_plot = plots.plot_embedding(encoded, pair, output / 'figures/encoding.svg')
display(SVG(filename=str(embedding_plot)))
```

<!-- notebook: runtime-figure -->
![Encoding](examples/human_embryo/process/figures/03_frozen_encoding.svg)
