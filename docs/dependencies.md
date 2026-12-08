# Dependencies

Field requires Python 3.10 or newer; the tested environment uses Python 3.11. Follow the [installation guide](Tutorial/INSTALL.md) for environment creation, compatible dependency profiles, and verification. The import and CLI are `field`; distribution metadata uses `fields`.

## Python packages

| Installation | Packages |
| --- | --- |
| Base | NumPy, SciPy, pandas, PyTorch, AnnData, h5py, scikit-learn, Matplotlib, POT, pynndescent, tqdm. |
| `python -m pip install '.[preprocessing]'` | Scanpy, BBKNN, leidenalg, igraph, scikit-misc. |
| `python -m pip install '.[embedding]'` | Transformers, Accelerate, safetensors, Numba. |
| `python -m pip install '.[test]'` | pytest. |
| `python -m pip install '.[dev]'` | pytest and build. |
| `python -m pip install '.[docs]'` | markdown-it-py and Pygments for HTML; IPython for visual Notebook display. |

These commands run from the repository root. Use a PyTorch build compatible with the host's CUDA environment for GPU work. Training and encoding default to CUDA. CPU encoding requires `device="cpu", precision="float32"`; CPU FM/endpoint training requires `gpu_resident_cache=False`. Resource needs depend on section size, gene panel, model configuration, and batch size.

## External resources

**Nicheformer.** Supply a local `model_dir` containing `config.json`, `vocab.json`, model weights, and the model's Python implementation. Encoding loads it with `local_files_only=True` and expects `get_embeddings` to return 512 columns. The encoder uses a fixed maximum token length of 1,500. These model files are separate from the Field package.

**Mouse mapping.** Supply an ortholog TSV with columns `Gene name`, `Human gene stable ID`, `Human homology type`, and `Human orthology confidence [0 low, 1 high]`. Mapping selects confident human orthologs represented in the Nicheformer vocabulary.

**Human mapping and normalization.** Supply the model's `model.h5ad` with its ordered 20,310-gene vocabulary, a gzip-compressed GTF, and an HGNC TSV with `ensembl_gene_id`, `status`, `symbol`, `alias_symbol`, and `prev_symbol`. Encoding also requires a frozen 20,310-element technology-mean vector and metadata recording `fit_split="train"`, `frozen=true`, and training `fit_sample_ids`. `fit_technology_mean` fits it from unique complete training sections.

**scSLAT.** Paired ICPC requires a working scSLAT installation in addition to the preprocessing extra. Install scSLAT and its matching PyTorch/CUDA graph dependencies separately. Field checks that the scSLAT backend is importable when ICPC starts.

**Model and data resources.** Supply trained flow/decoder checkpoints, normalization and scale resources, and prepared training caches or evaluation references for the operation being run. Package installation does not create these inputs. Their schemas are listed in the [data contract](data.md).

The exact package groups are defined in [pyproject.toml](../pyproject.toml). See the [tutorial](Tutorial/TUTORIAL.md) for workflow configuration.
