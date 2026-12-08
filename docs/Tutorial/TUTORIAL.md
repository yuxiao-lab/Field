# Predicting mouse embryo development from a single spatial snapshot


## 1. Load configuration and data

```bash
cd docs/Tutorial
```

```python
# Field tutorial step: setup
from pathlib import Path
import json

import anndata as ad
import numpy as np
import pandas as pd
from field import PredictionConfig, predict
from field.inference.preparation import prepare_source
from field.encoder import embed_source, validate_source_embedding
from field.evaluation import build_evaluation_reference, evaluate_prediction
from field.visualization import plot_spatial_comparison, plot_nine_metric_scores
from examples.mouse_prediction.tutorial_plots import (
    display_figure, plot_annotations, plot_embedding, plot_resampling,
)

config = json.loads(Path('configs/tutorial_mouse.json').read_text())
resource_dir = Path('../../resources').resolve()
data_dir = resource_dir / 'data/mouse'
model_dir = resource_dir / 'model'
output_dir = Path('outputs/mouse_E11p5_to_E12p5_full').resolve()
source_path = data_dir / 'E11.5_E1S4.MOSTA.h5ad'
observed_path = data_dir / 'E12.5_E1S2.MOSTA.h5ad'
prepared_dir = output_dir / 'source_preparation'
prepared_source = prepared_dir / 'source.h5ad'
embedding_cache = output_dir / 'source_encoded.npz'
prediction_path = output_dir / 'field_prediction.h5ad'
figure_dir = output_dir / 'figures'

source_raw = ad.read_h5ad(source_path, backed='r')
assert source_raw.obs_names.is_unique and source_raw.var_names.is_unique
assert source_raw.obsm['spatial'].shape[1] >= 2
assert config['encoder']['count_layer'] in source_raw.layers
annotation_colors = dict(zip(
    source_raw.obs['annotation'].cat.categories,
    source_raw.uns['annotation_colors'],
))
print('T1 cells × genes:', source_raw.shape)
```

<!-- notebook: runtime-output -->
```text
T1 cells × genes: (30775, 25798)
```

## 2. QC and optional ROI selection

```python
# Field tutorial step: prepare
prepare_source(source_path, prepared_dir, **config['qc'], roi=config['roi'])
source = ad.read_h5ad(prepared_source, backed='r')
qc_svg, qc_png = plot_annotations(
    {f'Before QC (n={source_raw.n_obs:,})': source_raw,
     f'After QC (n={source.n_obs:,})': source},
    annotation_colors, figure_dir / 'qc_before_after_annotation',
)
print('Cells:', source_raw.n_obs, '→', source.n_obs,
      '| Genes:', source_raw.n_vars, '→', source.n_vars)
display_figure(qc_png)
source_raw.file.close()
source.file.close()
```

<!-- notebook: runtime-output -->
```text
[source QC] (30775, 25798) -> (30662, 17191); cells >= 60 genes, genes >= 60 cells
Cells: 30775 → 30662 | Genes: 25798 → 17191
```

<!-- notebook: runtime-figure -->
![Before and after QC](examples/mouse_prediction/published_figures/02_qc.png)

## 3. Encoding

Generate 512-dimensional molecular embeddings with the frozen Nicheformer encoder.

```python
# Field tutorial step: encode
embedding_cache = embed_source(
    prepared_source, embedding_cache,
    model_dir=str(resource_dir / 'nicheformer'),
    ortholog_table=str(resource_dir / 'encoder/mouse_human_orthologs.tsv'),
    **config['encoder'],
)
source = ad.read_h5ad(prepared_source, backed='r')
validate_source_embedding(source, embedding_cache)
with np.load(embedding_cache, allow_pickle=False) as cache:
    assert cache['embedding'].shape == (source.n_obs, 512)
    assert np.array_equal(cache['cell_id'].astype(str), source.obs_names.astype(str))
    print('Embedding:', cache['embedding'].shape)

source.file.close()

embedding_plot = plot_embedding(embedding_cache, annotation_colors, figure_dir / 'embedding_annotation')
display_figure(embedding_plot['png'])
```

<!-- notebook: runtime-output -->
```text
Loading weights: 100%|██████████| 161/161 [00:00<00:00, 9670.52it/s]
[embedding] 64/30,662 cells
...
[embedding] 30,662/30,662 cells
Embedding: (30662, 512)
```

<!-- notebook: runtime-figure -->
![Molecular embeddings](examples/mouse_prediction/published_figures/03_embedding.png)

## 4. Generate predictions

Load the model resources and specify the source and target stages. Time conditions and spatial scales are read from the model configuration.

```python
# Field tutorial step: configure_prediction
from examples.mouse_prediction.parameters import prediction_stage_parameters

stage_parameters = prediction_stage_parameters('E11.5', 'E12.5', model_dir)
prediction_config = PredictionConfig(
    source_h5ad=str(prepared_source),
    source_cache=str(embedding_cache),
    output_path=str(prediction_path),
    flow_checkpoint=str(model_dir / 'selected_flow.pt'),
    decoder_checkpoint=str(model_dir / 'full_decoder.pt'),
    normalization=str(model_dir / 'normalization.npz'),
    decoder_genes=str(model_dir / 'decoder_genes.csv'),
    decoder_mean=str(model_dir / 'decoder_mean.npy'),
    decoder_std=str(model_dir / 'decoder_std.npy'),
    parent_flow_checkpoint=str(model_dir / 'parent_flow.pt'),
    pair_id='E11.5_E1S4__E12.5_E1S2',
    **stage_parameters,
    **config['prediction'],
)
```

```python
# Field tutorial step: predict
prediction_path = predict(prediction_config)
source = ad.read_h5ad(prepared_source, backed='r')
result = ad.read_h5ad(prediction_path, backed='r')
assert not bool(result.uns['forecast_provenance']['target_T2_used'])
assert result.obsm['spatial'].shape == (result.n_obs, 2)
assert {'source_parent_cell', 'source_parent_index'} <= set(result.obs.columns)
print('Predicted cells × genes:', result.shape)

panels = {f'Input E11.5\nn = {source.n_obs:,}': source,
          f'Predicted E12.5\nn = {result.n_obs:,}': result}
plot_spatial_comparison(panels, figure_dir / 'predicted_spatial.svg')
spatial_png = plot_spatial_comparison(panels, figure_dir / 'predicted_spatial.png')
display_figure(spatial_png)
source.file.close()
result.file.close()
```

<!-- notebook: runtime-output -->
```text
[rollout] pair cells=4,096/30,662
...
[rollout] pair cells=30,662/30,662
Predicted cells × genes: (53790, 29898)
```

<!-- notebook: runtime-figure -->
![Spatial predictions](examples/mouse_prediction/published_figures/04_prediction.png)

```python
# Field tutorial step: plot_resampling
sampling_plot = plot_resampling(prepared_source, prediction_path, figure_dir / 'source_resampling')
display_figure(sampling_plot['png'])
```

<!-- notebook: runtime-figure -->
![Cell resampling](examples/mouse_prediction/published_figures/07_sampling.png)

## 5. Observed and predicted expression

```python
# Field tutorial step: marker_plot
from examples.mouse_prediction.marker_comparison import plot_marker_reference_style

observed = ad.read_h5ad(observed_path, backed='r')
result = ad.read_h5ad(prediction_path, backed='r')
marker_paths = plot_marker_reference_style(
    observed, result, config['markers'], figure_dir / 'markers_reference_style',
)
display_figure(marker_paths['png'])
observed.file.close()
result.file.close()
```

<!-- notebook: runtime-figure -->
![Observed and predicted Tnni1 expression](examples/mouse_prediction/published_figures/05_markers.png)

## 6. Independent evaluation

```python
# Field tutorial step: evaluate
reference = build_evaluation_reference(
    source_path, observed_path,
    pair_key=prediction_config.pair_id,
    spatial_key='spatial', label_key='annotation',
    cell_cap=15000, **config['qc'],
)
score_path = output_dir / 'evaluation/nine_metrics.json'
score_path.parent.mkdir(parents=True, exist_ok=True)
scores = evaluate_prediction(
    prediction_path, reference, model_label='Field',
    sampling_key='E11.5_E1S4__E12.5_E1S2FM+CAdirect_forecastprediction',
    sampling_npz=config['evaluation']['sampling_npz'], output_json=score_path,
)
summary = dict(scores['scores'])
summary.update(CNS=scores['cell_number_skill'], Overall=scores['group442_total_score'])
print(pd.Series(summary).round(4))
score_svg = plot_nine_metric_scores(scores, figure_dir / 'nine_metrics.svg', title='Field | independent test')
display_figure(score_svg)
```

<!-- notebook: runtime-output -->
```text
DES         0.7920
DCS         0.7096
MMDS        0.6834
CSS         0.5477
SDDS        0.8123
ODS         0.8358
TSRS        0.9281
NFS         0.6235
CNS         0.8819
Overall    76.9604
dtype: float64
```

<!-- notebook: runtime-figure -->
![Nine metrics and the overall score](examples/mouse_prediction/published_figures/06_scores.svg)

## 7. Downstream analysis

Generate spatial positions, velocities, molecular states and expression at intermediate time points, then assign tissue labels with the frozen classifier.

```python
# Field tutorial step: downstream_setup
from examples.mouse_prediction.developmental_run import generate_development, plot_tissue_dynamics
from examples.mouse_prediction.velocity_small_view import plot_velocity_small_view
from field.visualization import (
    plot_cell_trajectories, plot_cell_number_trajectories,
    plot_state_transitions, plot_gene_expression_trajectories,
)

development_palette = json.loads(Path('configs/mouse_tissue_palette.json').read_text())
development = generate_development(
    prediction_config, output_dir / 'developmental_data',
    annotation_model_dir=resource_dir / 'annotation/mouse_train16',
    palette=development_palette, observed_target=observed_path,
    source_age=11.5, target_age=12.5,
)
print('Predicted stages:', sorted(development['counts'].query("role == 'predicted'")['age'].unique()))
developmental_dir = figure_dir / 'developmental_analysis_clean'
developmental_dir.mkdir(parents=True, exist_ok=True)
```

<!-- notebook: runtime-output -->
```text
[rollout] pair cells=4,096/30,662
...
[rollout] pair cells=30,662/30,662
E11.6: 32,548 predicted cells; expression and predicted tissue annotations saved
E11.7: 34,522 predicted cells; expression and predicted tissue annotations saved
E11.8: 36,586 predicted cells; expression and predicted tissue annotations saved
E11.9: 38,746 predicted cells; expression and predicted tissue annotations saved
E12.0: 41,002 predicted cells; expression and predicted tissue annotations saved
E12.1: 43,359 predicted cells; expression and predicted tissue annotations saved
E12.2: 45,817 predicted cells; expression and predicted tissue annotations saved
E12.3: 48,375 predicted cells; expression and predicted tissue annotations saved
E12.4: 51,034 predicted cells; expression and predicted tissue annotations saved
E12.5: 53,790 predicted cells; expression and predicted tissue annotations saved
Predicted stages: [11.6, 11.7, 11.8, 11.9, 12.0, 12.1, 12.2, 12.3, 12.4, 12.5]
```

### 7.1. Spatial velocity and cell trajectories

```python
# Field tutorial step: downstream_spatial
velocity = plot_velocity_small_view(development, developmental_dir / 'spatial_velocity.svg')
trajectories = plot_cell_trajectories(
    development['frames'], development['trajectory'],
    developmental_dir / 'cell_trajectories.svg', palette=development['palette'],
    show_notes=False, show_panel_labels=False,
)
display_figure(velocity)
display_figure(trajectories)
```

<!-- notebook: runtime-figure -->
![Spatial velocity within tissue](examples/mouse_prediction/published_figures/09_velocity.svg)

<!-- notebook: runtime-figure -->
![Cell trajectories](examples/mouse_prediction/published_figures/10_trajectories.svg)

### 7.2. Tissue and population dynamics

```python
# Field tutorial step: downstream_population
tissue = plot_tissue_dynamics(
    development, developmental_dir / 'tissue_dynamics.svg',
    tissues=['Dermomyotome', 'Muscle'],
)
counts = plot_cell_number_trajectories(
    development['counts'], developmental_dir / 'cell_numbers.svg',
    palette=development['palette'], groups=[['Dermomyotome', 'Muscle']],
    show_notes=False, show_panel_labels=False,
)
transitions = plot_state_transitions(
    development['nodes'], development['edges'],
    developmental_dir / 'state_transitions.svg', palette=development['state_palette'],
    origins=['Dermomyotome'], show_notes=False, show_panel_labels=False,
)
display_figure(tissue)
display_figure(counts)
display_figure(transitions)
```

<!-- notebook: runtime-figure -->
![Tissue-state dynamics](examples/mouse_prediction/published_figures/11_tissue_dynamics.svg)

<!-- notebook: runtime-figure -->
![Cell-number dynamics](examples/mouse_prediction/published_figures/12_cell_numbers.svg)

<!-- notebook: runtime-figure -->
![Predicted state transitions](examples/mouse_prediction/published_figures/13_state_transitions.svg)

### 7.3. Gene expression trajectories

```python
# Field tutorial step: downstream_expression
expression = plot_gene_expression_trajectories(
    development['expression'], developmental_dir / 'gene_trajectories.svg',
    scope='Dermomyotome_origin', show_notes=False, show_panel_labels=False,
)
display_figure(expression)
```

<!-- notebook: runtime-figure -->
![Gene expression trajectories](examples/mouse_prediction/published_figures/14_gene_trajectories.png)
