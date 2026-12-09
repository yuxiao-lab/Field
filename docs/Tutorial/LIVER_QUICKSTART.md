# Modelling liver development: a complete workflow

[Default parameters](configs/liver_quickstart.json)

Preprocess, train and predict liver development from CS14–15 to CS17 using the liver and surrounding tissue. Run the code from `docs/Tutorial`.

## 1. Load data and pairs

Use the **Python (Field ICPC)** kernel for preprocessing.

```python
from pathlib import Path
import json
import anndata as ad
import pandas as pd
from IPython.display import SVG, display
from examples import input_workflow as workflow
from examples.liver_quickstart import plots

resource_dir = Path('../../resources').resolve()
output = Path('outputs/liver').resolve()
figure_dir = output / 'figures'
config = json.loads(Path('configs/liver_quickstart.json').read_text())
defaults = json.loads(Path('configs/tutorial_human.json').read_text())
pairs = workflow.read_input_pairs(resource_dir / 'liver/input_pairs.csv', resource_dir / 'liver')
pair = pairs.loc[pairs['split'].eq('train')].iloc[0]
source = ad.read_h5ad(pair['source_h5ad'], backed='r')
print('T1:', source.shape, '| pairs:', pairs['split'].value_counts().to_dict())
source.file.close()
```

The data comprise 6 training pairs, 2 validation pairs and 2 test pairs.

## 2. ROI selection, QC and ICPC

Use the **Field ICPC** environment for this section; in Jupyter, select **Python (Field ICPC)**.

### 2.1. Import modules and load inputs

```python
from pathlib import Path
import json
import anndata as ad
import pandas as pd
from IPython.display import SVG, display
from examples import input_workflow as workflow
from examples.liver_quickstart import plots

resource_dir = Path('../../resources').resolve()
output = Path('outputs/liver').resolve()
figure_dir = output / 'figures'
config = json.loads(Path('configs/liver_quickstart.json').read_text())
defaults = json.loads(Path('configs/tutorial_human.json').read_text())
pairs = workflow.read_input_pairs(resource_dir / 'liver/input_pairs.csv', resource_dir / 'liver')
pair = pairs.loc[pairs['split'].eq('train')].iloc[0]
```

### 2.2. Select the ROI and apply QC

```python
sections = workflow.prepare_sections(
    pairs, resource_dir / 'liver/orientation.json', output / 'preprocessing',
    roi=config['roi'], qc=defaults['qc'],
)
roi_plot = plots.plot_roi_qc(sections, pair, figure_dir / 'roi_qc.svg')
display(SVG(filename=str(roi_plot)))
```

<!-- notebook: runtime-figure -->
![ROI selection and QC](examples/liver_quickstart/published_figures/roi_qc.png)

### 2.3. Run ICPC

```python
reviews = workflow.preprocess_pairs(
    pairs, sections, output / 'icpc', icpc_options=config['icpc'],
)
decisions_file = output / 'icpc/label_decisions.csv'
display(pd.read_csv(decisions_file, keep_default_na=False))
```

### 2.4. Review cluster pairs

Assess whether each ICPC cluster has a plausible cross-stage spatial correspondence for paired single-unit training. (This review can be performed manually or with AI assistance. The results shown in this tutorial use AI-generated review decisions.)

Copy this prompt into ChatGPT/Codex. Provide the listed files and images if they are not locally accessible.

```prompt
Review the current liver ICPC cluster pairs (CS14–15 → CS17).

Inputs:
- outputs/liver/icpc/label_decisions.csv
- outputs/liver/icpc/<pair_id>/review/prompt.txt
- outputs/liver/icpc/<pair_id>/review/manifest.json
- All cluster images referenced by each manifest.json

Inspect every cluster using the criteria in prompt.txt.
Assign label1 for suitable paired single-unit training;
assign label2 for unsuitable or uncertain correspondence.
Keep every pair_id and cluster_id unchanged.
Record your model identity in reviewer and a short reason.

Save outputs/liver/icpc/review_decisions.csv with columns:
pair_id,cluster_id,training_label,reviewer,reason
```

For manual review, fill the same CSV and record your reviewer name.

**Output table:** `outputs/liver/icpc/review_decisions.csv`

| pair_id | cluster_id | training_label | reviewer | reason |
|---|---|---|---|---|
| example_pair | iter00_c0 | label1 | model:Codex | Plausible spatial correspondence. |
| example_pair | iter00_c1 | label2 | model:Codex | Correspondence is uncertain. |

Illustrative IDs and decisions only. Preserve all IDs from the current input table. For manual review, use your reviewer identity (e.g. `human:reviewer_01`). The first four columns are required; `reason` is optional.

### 2.5. Apply review decisions

Save the completed CSV before continuing.


```python
decisions_file = output / 'icpc/review_decisions.csv'
reviewed_pairs = workflow.apply_manual_review(
    reviews, decisions_file, output / 'reviewed',
)
icpc_plot = plots.plot_icpc(reviewed_pairs.iloc[0], figure_dir / 'icpc.svg')
display(SVG(filename=str(icpc_plot)))
sections = workflow.canonical_sections(reviewed_pairs, sections, output / 'canonical')
```

<!-- notebook: runtime-figure -->
![ICPC](examples/liver_quickstart/published_figures/icpc.png)

## 3. Training units and encoding

Switch to the **Python (Field)** kernel and continue from the saved files.

```python
from pathlib import Path
import json
import anndata as ad
import pandas as pd
from IPython.display import SVG, display
from examples import input_workflow as workflow
from examples.liver_quickstart import plots

resource_dir = Path('../../resources').resolve()
output = Path('outputs/liver').resolve()
figure_dir = output / 'figures'
config = json.loads(Path('configs/liver_quickstart.json').read_text())
defaults = json.loads(Path('configs/tutorial_human.json').read_text())
pairs = workflow.read_input_pairs(resource_dir / 'liver/input_pairs.csv', resource_dir / 'liver')
sections = pd.read_csv(output / 'canonical/sections.csv', keep_default_na=False)
reviewed_pairs = pd.read_csv(output / 'reviewed/reviewed_pairs.csv', keep_default_na=False)
units = workflow.build_units(
    reviewed_pairs, output / 'units', **config['units'],
)
encoder = dict(
    defaults['encoder'], model_dir=str(resource_dir / 'nicheformer'),
    gtf_path=str(resource_dir / 'encoder/human/Homo_sapiens.GRCh38.115.gtf.gz'),
    hgnc_path=str(resource_dir / 'encoder/human/hgnc_complete_set.txt'),
)
mean_paths = workflow.prepare_encoder_mean(sections, output / 'encoder', encoder)
encoder.update(mean_paths)
encoded = workflow.encode_sections(sections, output / 'encoded', encoder)
prepared = workflow.prepare_training_resources(
    reviewed_pairs, sections, encoded, output / 'prepared', count_layer='counts',
)
print(units.groupby(['split', 'unit_level']).size())
example_pair = reviewed_pairs.iloc[0]
unit_plot = plots.plot_units(units, example_pair, figure_dir / 'units.svg')
embedding_plot = plots.plot_embedding(encoded, example_pair, figure_dir / 'embedding.svg')
display(SVG(filename=str(unit_plot)))
display(SVG(filename=str(embedding_plot)))
```

<!-- notebook: runtime-figure -->
![Training units](examples/liver_quickstart/published_figures/units.png)

<!-- notebook: runtime-figure -->
![Molecular embeddings](examples/liver_quickstart/published_figures/embedding.png)

## 4. U-FGW and whole-section UOT

```python
from field.data_preprocessing import prepare_flow_manifest
from field.transport import TransportConfig

training_sections = pd.read_csv(prepared / 'sections_encoded.csv', keep_default_na=False)
normalization, metadata = workflow.prepare_normalization(
    encoded, sections, output / 'normalization',
    pretrained=resource_dir / 'model/normalization.npz',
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
ot_plot = plots.plot_transport(output / 'flow', example_pair['pair_id'], figure_dir / 'transport.svg')
display(SVG(filename=str(ot_plot)))
```

<!-- notebook: runtime-figure -->
![U-FGW](examples/liver_quickstart/published_figures/transport.png)

## 5. Training and model selection

```python
from field.training import (
    FMTrainingConfig, DecoderTrainingConfig, EndpointFinetuningConfig,
    train_fm, train_decoder, train_endpoint_finetuning,
    select_training_checkpoints, PreparedEndpointStore,
)

training = config['training']
common = dict(
    stage_order=config['stage_order'], stage_time_map=config['stage_time_map'],
    normalization_path=output / 'flow/normalization.npz', frames_dir=output / 'flow/frames',
)
fm_result = train_fm(
    output / 'flow', output / 'fm', FMTrainingConfig(**training['fm']),
    pretrained_checkpoint=resource_dir / 'model/selected_flow.pt', **common,
)
decoder_result = train_decoder(
    prepared, output / 'decoder', DecoderTrainingConfig(**training['decoder']),
    gene_panel=prepared / 'resources/gene_panel.npy',
    statistics_path=prepared / 'decoder/train_gene_statistics.npz',
    pretrained_checkpoint=resource_dir / 'model/full_decoder.pt',
)
selected = select_training_checkpoints(output / 'fm', output / 'decoder', 'internal_val')
endpoint_prepared = output / 'endpoint_prepared'
plan = json.loads((endpoint_prepared / 'PLAN.json').read_text())
store = PreparedEndpointStore(endpoint_prepared, plan, selected['decoder_checkpoint'])
endpoint_result = train_endpoint_finetuning(
    output / 'flow', output / 'endpoint',
    selected['fm_checkpoint'], selected['decoder_checkpoint'], store,
    EndpointFinetuningConfig(**training['endpoint']), **common,
)
selection = dict(selected, flow_checkpoint=endpoint_result['last_checkpoint'])
(output / 'selected_model.json').write_text(json.dumps(selection, indent=2, default=str))
print('Selected FM / decoder:', selected['fm_epoch'], selected['decoder_epoch'])
training_plot = plots.plot_training(output, selection, figure_dir / 'training.svg')
display(SVG(filename=str(training_plot)))
```

<!-- notebook: runtime-figure -->
![Training curves](examples/liver_quickstart/published_figures/training.png)

## 6. Predict from held-out T1 sections

```python
from field import PredictionConfig, predict
from field.encoder import embed_source, validate_source_embedding
from field.visualization import plot_spatial_comparison

test_pairs = pairs.loc[pairs['split'].eq('test')]
test_sections = pd.read_csv(output / 'preprocessing/sections.csv', keep_default_na=False)
section_index = test_sections.set_index('section')
predictions = []
for _, test in test_pairs.iterrows():
    source_path = Path(section_index.loc[test['source_sample'], 'qc_h5ad'])
    source = ad.read_h5ad(source_path, backed='r')
    demo = output / 'prediction' / test['pair_id']
    demo.mkdir(parents=True, exist_ok=False)
    source_cache = embed_source(source_path, demo / 'source_encoded.npz', **encoder)
    validate_source_embedding(source, source_cache)
    prediction_config = PredictionConfig(
        source_h5ad=str(source_path), source_cache=str(source_cache),
        flow_checkpoint=selection['flow_checkpoint'], decoder_checkpoint=selection['decoder_checkpoint'],
        parent_flow_checkpoint=selection['fm_checkpoint'],
        normalization=str(output / 'flow/normalization.npz'),
        output_path=str(demo / 'prediction.h5ad'), pair_id=test['pair_id'],
        conditioning_t1=config['stage_time_map'][test['source_stage']],
        conditioning_t2=config['stage_time_map'][test['target_stage']],
        source_stage_id=config['stage_order'].index(test['source_stage']),
        target_stage_id=config['stage_order'].index(test['target_stage']),
        scale_ratio=workflow.prediction_scale(test, scale_path), scale_provenance=str(scale_path),
        source_frame=section_index.loc[test['source_sample'], 'frame'],
        **defaults['prediction'],
    )
    prediction_path = predict(prediction_config)
    prediction = ad.read_h5ad(prediction_path, backed='r')
    assert prediction.uns['forecast_provenance']['target_T2_used'] == False
    print(test['pair_id'], '| T1:', source.shape, '| Prediction:', prediction.shape)
    spatial_plot = plot_spatial_comparison(
        {'Input CS14–15': source, 'Predicted CS17': prediction}, demo / 'figures/spatial.svg',
    )
    display(SVG(filename=str(spatial_plot)))
    predictions.append(dict(pair_id=test['pair_id'], prediction_path=str(prediction_path)))
    prediction.file.close()
    source.file.close()

prediction_manifest = pd.DataFrame(predictions)
prediction_manifest.to_csv(output / 'prediction/predictions.csv', index=False)
```

## 7. Evaluation and gene expression

```python
from field.evaluation import build_evaluation_reference, evaluate_prediction
from field.visualization import plot_marker_comparison, plot_nine_metric_scores

predicted = prediction_manifest.set_index('pair_id')
score_rows = []
for _, test in test_pairs.iterrows():
    demo = output / 'prediction' / test['pair_id']
    source_expression = workflow.prepare_evaluation_expression(
        section_index.loc[test['source_sample'], 'h5ad'], demo / 'evaluation/source_cp10k.h5ad',
    )
    observed_path = workflow.prepare_evaluation_expression(
        section_index.loc[test['target_sample'], 'h5ad'], demo / 'evaluation/target_cp10k.h5ad',
    )
    reference = build_evaluation_reference(
        source_expression, observed_path, pair_key=test['pair_id'], **defaults['evaluation'],
    )
    prediction_path = Path(predicted.loc[test['pair_id'], 'prediction_path'])
    scores = evaluate_prediction(
        prediction_path, reference, model_label='Field_liver',
        sampling_key=test['pair_id'] + '_Field_liver', output_json=demo / 'metrics.json',
    )
    score_plot = plot_nine_metric_scores(scores, demo / 'figures/scores.svg', title=test['pair_id'])
    display(SVG(filename=str(score_plot)))
    observed = ad.read_h5ad(observed_path, backed='r')
    prediction = ad.read_h5ad(prediction_path, backed='r')
    marker_plot = plot_marker_comparison(
        {'Observed CS17': observed, 'Field CS17': prediction}, config['markers'],
        demo / 'figures/markers.svg',
    )
    display(SVG(filename=str(marker_plot)))
    observed.file.close()
    prediction.file.close()
    score_rows.append(dict(pair_id=test['pair_id'], **scores['scores'],
                           CNS=scores['cell_number_skill'], Overall=scores['group442_total_score']))

score_table = pd.DataFrame(score_rows).set_index('pair_id')
score_table.to_csv(output / 'prediction/test_scores.csv')
display(score_table.round(3))
```

<!-- notebook: runtime-figure -->
![Scores for both test pairs](assets/result_layout/20261208/test_scores_combined.svg)

<!-- notebook: runtime-figure -->
![ALB and AFP expression for both test pairs](assets/result_layout/20261208/test_markers_combined.svg)
