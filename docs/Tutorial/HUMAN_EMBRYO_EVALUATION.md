# 6. Evaluation


## 1. Nine metrics and the overall score

```python
from pathlib import Path
import json
import anndata as ad
import pandas as pd
from IPython.display import SVG, display
from field.evaluation import load_frozen_reference, evaluate_prediction
from field.visualization import plot_nine_metric_scores
from examples.human_embryo.marker_plots import plot_marker_comparison_horizontal
from examples.human_embryo import workflow

reference_run = Path('../../resources/human_reference').resolve()
output_dir = Path('outputs/human_embryo').resolve()
model = 'scratch'
paths = workflow.execution_paths(reference_run, output_dir, model=model)
selection = json.loads(paths['selection_file'].read_text())
tests = workflow.read_pairs(reference_run).query("split == 'test'")
rows, results = [], {}
paths['evaluation_dir'].mkdir(parents=True, exist_ok=True)
for pair_id in tests['pair_id']:
    config = workflow.prediction_config_for_run(reference_run, output_dir, selection, pair_id, model=model)
    reference_config, sampling_key = workflow.reference_for_pair(reference_run, pair_id, model=model)
    reference = load_frozen_reference(reference_config)
    result = evaluate_prediction(
        config.output_path, reference, model_label='Field', sampling_key=sampling_key,
        output_json=paths['evaluation_dir'] / (pair_id + '.json'),
    )
    results[pair_id] = result
    rows.append(dict(pair_id=pair_id, **result['scores'],
                     CNS=result['cell_number_skill'], Overall=result['group442_total_score']))
scores = pd.DataFrame(rows)
scores.to_csv(paths['evaluation_dir'] / 'per_pair_nine_metrics.csv', index=False)
metrics = ['DES', 'DCS', 'MMDS', 'CSS', 'SDDS', 'ODS', 'TSRS', 'NFS', 'CNS', 'Overall']
print(scores[metrics].agg(['mean', 'std']).round(3))
pair_id = 'CS12-13_E2S6__CS17_E1S5'
score_plot = plot_nine_metric_scores(results[pair_id], output_dir / model / 'figures/example_scores.svg')
display(SVG(filename=str(score_plot)))
```

<!-- notebook: runtime-figure -->
![Nine metrics](examples/human_embryo/latest_results/figures/example_scores.svg)

## 2. Visualize gene expression

```python
run = workflow.load_run(reference_run, model=model)
pair = next(item for item in run['pairs'] if item['pair_id'] == pair_id)
observed_path = Path(pair['observed_h5ad'])
config = workflow.prediction_config_for_run(reference_run, output_dir, selection, pair_id, model=model)
prediction_path = Path(config.output_path)
observed = ad.read_h5ad(observed_path, backed='r')
prediction = ad.read_h5ad(prediction_path, backed='r')
marker_plot = plot_marker_comparison_horizontal(
    {'Observed': observed, 'Field': prediction}, ['MYL4'],
    output_dir / model / 'figures/example_myl4_horizontal.svg',
)
display(SVG(filename=str(marker_plot)))
observed.file.close()
prediction.file.close()
```

<!-- notebook: runtime-figure -->
![MYL4 expression](examples/human_embryo/latest_results/figures/example_myl4_horizontal.svg)
