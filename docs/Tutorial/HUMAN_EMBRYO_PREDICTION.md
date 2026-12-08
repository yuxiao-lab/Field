# 5. Independent prediction

## 1. Load inputs and models

```python
from pathlib import Path
import json
import anndata as ad
import pandas as pd
from IPython.display import SVG, display
from field import PredictionConfig, predict
from field.encoder import embed_source, validate_source_embedding
from field.visualization import plot_spatial_comparison
from examples import input_workflow as workflow
from examples.human_embryo import from_raw as human

resource_dir = Path('../../resources').resolve()
model = 'scratch'
output = Path('outputs/human_embryo').resolve() / model
config = human.settings()
defaults = json.loads(Path('configs/tutorial_human.json').read_text())
selection = json.loads((output / 'selected_model.json').read_text())
pairs = workflow.read_input_pairs(resource_dir / 'human_embryo/pair_manifest.csv', resource_dir)
tests = pairs.loc[pairs['split'].eq('test')]
section_index = pd.read_csv(output / 'preprocessing/sections.csv', keep_default_na=False).set_index('section')
encoder = human.encoder_options(resource_dir, output)
scale_path = output / 'stage_scale.json'
print('Independent test pairs:', len(tests))
```

## 2. Generate predictions

```python
predictions = []
for _, pair in tests.iterrows():
    source_path = Path(section_index.loc[pair['source_sample'], 'qc_h5ad'])
    demo = output / 'predictions' / pair['pair_id']
    demo.mkdir(parents=True, exist_ok=False)
    source_cache = embed_source(source_path, demo / 'source_encoded.npz', **encoder)
    source = ad.read_h5ad(source_path, backed='r')
    validate_source_embedding(source, source_cache)
    prediction_config = PredictionConfig(
        source_h5ad=str(source_path), source_cache=str(source_cache),
        output_path=str(demo / 'prediction.h5ad'), pair_id=pair['pair_id'],
        flow_checkpoint=selection['flow_checkpoint'], decoder_checkpoint=selection['decoder_checkpoint'],
        parent_flow_checkpoint=selection['fm_checkpoint'],
        normalization=str(output / 'flow/normalization.npz'),
        conditioning_t1=config['stage_time_map'][pair['source_stage']],
        conditioning_t2=config['stage_time_map'][pair['target_stage']],
        source_stage_id=config['stage_order'].index(pair['source_stage']),
        target_stage_id=config['stage_order'].index(pair['target_stage']),
        scale_ratio=workflow.prediction_scale(pair, scale_path), scale_provenance=str(scale_path),
        source_frame=section_index.loc[pair['source_sample'], 'frame'],
        **defaults['prediction'],
    )
    prediction_path = predict(prediction_config)
    prediction = ad.read_h5ad(prediction_path, backed='r')
    assert not bool(prediction.uns['forecast_provenance']['target_T2_used'])
    print(pair['pair_id'], '| T1:', source.shape, '| Prediction:', prediction.shape)
    predictions.append(dict(pair_id=pair['pair_id'], prediction_path=str(prediction_path)))
    prediction.file.close()
    source.file.close()
prediction_manifest = pd.DataFrame(predictions)
prediction_manifest.to_csv(output / 'predictions/predictions.csv', index=False)
```

```python
pair_id = 'CS12-13_E2S6__CS17_E1S5'
pair = tests.set_index('pair_id').loc[pair_id]
source = ad.read_h5ad(section_index.loc[pair['source_sample'], 'qc_h5ad'], backed='r')
prediction = ad.read_h5ad(prediction_manifest.set_index('pair_id').loc[pair_id, 'prediction_path'], backed='r')
spatial_plot = plot_spatial_comparison({'Input': source, 'Field': prediction}, output / 'figures/prediction.svg')
display(SVG(filename=str(spatial_plot)))
source.file.close()
prediction.file.close()
```

<!-- notebook: runtime-figure -->
![Held-out predictions](examples/human_embryo/prediction/figures/04_prediction.png)
