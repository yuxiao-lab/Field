# Field

Field models changes in spatial transcriptomic cell populations between stages. It combines frozen Nicheformer embeddings, transport supervision, three learned flow fields, and a gene-expression decoder to predict expression, spatial coordinates, and cell abundance from one source section.

Version: **0.4.0** · Python import: `field` · CLI: `field` · Distribution metadata: `fields`

## Features

- Source QC, ROI selection, spatial cleanup, paired ICPC, and training-unit construction.
- Mouse and human encoding into 512-dimensional molecular states.
- UFGW supervision for single/composite units and sparse unbalanced optimal transport for whole units.
- Flow-matching training, residual decoder training, and `endpoint_finetuning`.
- Forward and reverse prediction, population resampling, spatial calibration, and H5AD export.
- Nine-metric evaluation against frozen references and spatial, marker, and score plots.

## Installation

Install from this source checkout in a Python 3.10+ environment:

```bash
python -m pip install .
field --version
```

The distribution is `fields` and the Python import is `field`. The [installation guide](docs/Tutorial/INSTALL.md) covers fresh environments, tested dependency profiles, GPU setup, optional preprocessing/embedding packages, and installation checks. The tested Python 3.11 profiles are also included under [requirements](requirements). Install the appropriate CPU or CUDA PyTorch build before Field when following those profiles.

## Tutorial resources

The source release includes tutorial notebooks, Python cells, HTML pages, local display assets, and small configuration files. Large input data, pretrained models, encoder resources, and prepared human reference data are separate local bundles; they are not included in Git, the wheel, or the sdist.

See [resources/README.md](resources/README.md) for the bundle layout, checksums, profiles, and installation instructions. With the supplied bundles beside this checkout, install the resources for the mouse tutorial with:

```bash
python tools/install_tutorial_resources.py --bundle-root ../bundles --profile mouse
```

Use the `liver` or `human` profile for those tutorials. The resource catalog records the supplied files and their SHA-256 checksums. These instructions use local bundles; no hosted download release has been published as part of this preparation.

## Use

Each CLI operation reads keyword arguments from a JSON configuration. Relative file paths resolve beside that JSON file. For example, after preparing a prediction configuration and its resources:

```bash
field predict --config predict.json
```

The corresponding Python entry point is:

```python
from field import PredictionConfig, predict

config = PredictionConfig.load("predict.json")
output = predict(config)
```

Prediction requires a source H5AD and matching encoder cache, flow and decoder checkpoints, frozen normalization, stage conditioning, and a scale ratio with training provenance. It writes decoded expression for the full checkpoint gene panel, predicted XY, source-parent identities, and provenance into an H5AD file.

For training, split original sections into disjoint training, validation, and test sets before constructing derived units. Single units use eligible `label1` cells; `label2` cells participate in composite/whole units. Retain each section's whole-section XY frame when selecting ROIs. Decoder and endpoint training require the prepared cache layout documented below.

## Documentation

- [Installation](docs/Tutorial/INSTALL.md): environment setup and verification.

- [Tutorial module](docs/Tutorial/README.md): step-by-step prediction and module workflow.
- [HTML tutorial](docs/Tutorial/index.html), [notebook](docs/Tutorial/Field_tutorial.ipynb), and [Python cells](docs/Tutorial/Field_tutorial.py).
- [Model](docs/model.md): states, transport, training stages, and evaluation.
- [Data contract](docs/data.md): H5AD fields, manifests, caches, and prepared training resources.
- [Dependencies](docs/dependencies.md): optional packages and external resources.

## Tests

```bash
python -m pip install '.[test,preprocessing,embedding]'
python -m pytest tests -q
```

CI runs the synthetic CPU tests against a built wheel. It also checks that wheel/sdist contents contain the package and evaluation protocol, retain the BSD license and dependency profiles, and exclude tutorial outputs and external resources. Full tutorial inference and training require the separate resources above.

To build and inspect the Python distributions locally:

```bash
python -m pip install build
python -m build
python tools/verify_distributions.py dist/*.tar.gz dist/*.whl
```

## License

BSD 3-Clause. See [LICENSE](LICENSE).
