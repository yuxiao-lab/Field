# 6. Evaluation

## 1. Nine metrics and the overall score

```python
from pathlib import Path
import json
import anndata as ad
import pandas as pd
from IPython.display import SVG, display
from field.evaluation import build_evaluation_reference, evaluate_prediction
from field.visualization import plot_nine_metric_scores
from examples.human_embryo.marker_plots import plot_marker_comparison_horizontal
from examples import input_workflow as workflow

resource_dir = Path('../../resources').resolve()
model = 'scratch'
output = Path('outputs/human_embryo').resolve() / model
defaults = json.loads(Path('configs/tutorial_human.json').read_text())
pairs = workflow.read_input_pairs(resource_dir / 'human_embryo/pair_manifest.csv', resource_dir)
tests = pairs.loc[pairs['split'].eq('test')]
section_index = pd.read_csv(output / 'preprocessing/sections.csv', keep_default_na=False).set_index('section')
predictions = pd.read_csv(output / 'predictions/predictions.csv').set_index('pair_id')
rows, results = [], {}
for _, pair in tests.iterrows():
    pair_id = pair['pair_id']
    demo = output / 'evaluation' / pair_id
    source_expression = workflow.prepare_evaluation_expression(
        section_index.loc[pair['source_sample'], 'h5ad'], demo / 'source_cp10k.h5ad',
    )
    observed_path = workflow.prepare_evaluation_expression(
        section_index.loc[pair['target_sample'], 'h5ad'], demo / 'target_cp10k.h5ad',
    )
    reference = build_evaluation_reference(
        source_expression, observed_path, pair_key=pair_id, **defaults['evaluation'],
    )
    result = evaluate_prediction(
        predictions.loc[pair_id, 'prediction_path'], reference,
        model_label='Field', sampling_key=pair_id + '_Field', output_json=demo / 'metrics.json',
    )
    results[pair_id] = result
    rows.append(dict(pair_id=pair_id, **result['scores'],
                     CNS=result['cell_number_skill'], Overall=result['group442_total_score']))
scores = pd.DataFrame(rows)
scores.to_csv(output / 'evaluation/per_pair_nine_metrics.csv', index=False)
metrics = ['DES', 'DCS', 'MMDS', 'CSS', 'SDDS', 'ODS', 'TSRS', 'NFS', 'CNS', 'Overall']
print(scores[metrics].agg(['mean', 'std']).round(3))
pair_id = 'CS12-13_E2S6__CS17_E1S5'
score_plot = plot_nine_metric_scores(results[pair_id], output / 'figures/example_scores.svg')
display(SVG(filename=str(score_plot)))
```

<!-- notebook: runtime-figure -->
![Nine metrics](examples/human_embryo/latest_results/figures/example_scores.svg)

## 2. Visualize gene expression

```python
observed = ad.read_h5ad(output / 'evaluation' / pair_id / 'target_cp10k.h5ad', backed='r')
prediction = ad.read_h5ad(predictions.loc[pair_id, 'prediction_path'], backed='r')
marker_plot = plot_marker_comparison_horizontal(
    {'Observed': observed, 'Field': prediction}, ['MYL4'],
    output / 'figures/example_myl4_horizontal.svg',
)
display(SVG(filename=str(marker_plot)))
observed.file.close()
prediction.file.close()
```

<!-- notebook: runtime-figure -->
![MYL4 expression](examples/human_embryo/latest_results/figures/example_myl4_horizontal.svg)
