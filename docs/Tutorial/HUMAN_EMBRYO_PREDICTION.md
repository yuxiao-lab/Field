# 5. Independent prediction


Predict the 12 held-out test pairs using their T1 sections, embeddings and training-set scales.

## 1. Load inputs and models

```python
from pathlib import Path
import json
import anndata as ad
from IPython.display import SVG, display
from field import predict
from field.visualization import plot_spatial_comparison
from examples.human_embryo import workflow

reference_run = Path('../../resources/human_reference').resolve()
output_dir = Path('outputs/human_embryo').resolve()
model = 'scratch'
paths = workflow.execution_paths(reference_run, output_dir, model=model)
selection = json.loads(paths['selection_file'].read_text())
pairs = workflow.read_pairs(reference_run)
tests = pairs.loc[pairs['split'].eq('test')]
print('Independent test pairs:', len(tests))
```

## 2. Generate predictions

```python
predictions = {}
for pair_id in tests['pair_id']:
    prediction_config = workflow.prediction_config_for_run(
        reference_run, output_dir, selection, pair_id, model=model,
    )
    source = ad.read_h5ad(prediction_config.source_h5ad, backed='r')
    print(pair_id, '| T1:', source.shape)
    source.file.close()
    predictions[pair_id] = predict(prediction_config)

pair_id = 'CS12-13_E2S6__CS17_E1S5'
prediction_config = workflow.prediction_config_for_run(
    reference_run, output_dir, selection, pair_id, model=model,
)
source = ad.read_h5ad(prediction_config.source_h5ad, backed='r')
prediction = ad.read_h5ad(predictions[pair_id], backed='r')
assert not bool(prediction.uns['forecast_provenance']['target_T2_used'])
print('Predicted cells × genes:', prediction.shape)
spatial_plot = plot_spatial_comparison(
    {'Input': source, 'Field': prediction}, output_dir / model / 'figures/prediction.svg',
)
display(SVG(filename=str(spatial_plot)))
source.file.close()
prediction.file.close()
```

<!-- notebook: runtime-figure -->
![Held-out predictions](examples/human_embryo/prediction/figures/04_prediction.png)
