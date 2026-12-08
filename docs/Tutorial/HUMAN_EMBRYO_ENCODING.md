# 2. Encoding


## 1. Load embeddings and cell indices

```python
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from IPython.display import SVG, display
from examples.human_embryo import workflow
from examples import workflow_plots as plots

reference_run = Path('../../resources/human_reference').resolve()
output_dir = Path('outputs/human_embryo').resolve()
model = 'scratch'
pairs = workflow.read_pairs(reference_run)
pair = pairs.loc[pairs['split'].eq('train')].iloc[0]
encoded = workflow.encoder_sections(reference_run, model=model)
record = encoded.set_index('sample_id').loc[pair['source_sample']]
cache_path = Path(record['cache_file'])
source_path = Path(pair['T1_h5ad'])
source = ad.read_h5ad(source_path, backed='r')
with np.load(cache_path, allow_pickle=False) as cache:
    cell_ids = cache['obs_names'].astype(str)
    rows = pd.Index(cell_ids).get_indexer(source.obs_names.astype(str))
    embedding = cache['embedding']
assert (rows >= 0).all() and embedding.shape[1] == 512
assert np.isfinite(embedding[rows]).all()
print('Embedding:', embedding.shape, '| paired source cells:', len(rows))
source.file.close()
```

## 2. Visualize molecular states

```python
embedding_plot = plots.plot_embedding(
    encoded, pair, output_dir / model / 'figures/encoding.svg',
)
display(SVG(filename=str(embedding_plot)))
```

<!-- notebook: runtime-figure -->
![Encoding](examples/human_embryo/process/figures/03_frozen_encoding.svg)
