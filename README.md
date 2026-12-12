# Field

Field models developmental changes in spatial transcriptomic cell populations. It combines Nicheformer embeddings, transport supervision, flow matching, and a gene-expression decoder to predict gene expression, spatial coordinates, and cell abundance from a source section.

**[Online tutorials](https://yuxiao-lab.github.io/Field/)**

## Features

- Spatial transcriptomic preprocessing, quality control, and molecular encoding.
- Transport-guided modelling of molecular, spatial, and population dynamics.
- Forward and reverse prediction with H5AD export.
- Evaluation and visualization of gene expression, cell trajectories, and tissue dynamics.

## Installation

Use Python 3.10 or later. Follow the [installation guide](https://yuxiao-lab.github.io/Field/Tutorial/INSTALL.html) for PyTorch, GPU, and optional dependency setup.

```bash
git clone https://github.com/yuxiao-lab/Field.git
cd Field
python -m pip install .
```

The package, Python import, and command-line interface are all named `field`.

## Tutorials

- [Mouse embryo](https://yuxiao-lab.github.io/Field/Tutorial/TUTORIAL.html): prediction, gene expression, cell trajectories, and tissue dynamics.
- [Liver development](https://yuxiao-lab.github.io/Field/Tutorial/LIVER_QUICKSTART.html): preprocessing, training, prediction, and evaluation.
- [Human embryo](https://yuxiao-lab.github.io/Field/Tutorial/HUMAN_EMBRYO_PREPROCESSING.html): preprocessing, encoding, transport, training, prediction, and evaluation.

Browse the [static tutorials](docs/Tutorial) or download the [matching notebooks and Python examples](https://github.com/yuxiao-lab/Field/archive/c03d8c03c6c25ab5d70fe18e42194719c97aaf67.zip) with the full Field source.

## Usage

Prepare the input data, model checkpoints, and a JSON configuration following the relevant tutorial. Example configurations are provided in [configs/examples](configs/examples).

```bash
field predict --config predict.json
```

The same operation is available through Python:

```python
from field import PredictionConfig, predict

config = PredictionConfig.load("predict.json")
output = predict(config)
```

## Data and models

Download the pretrained [model resources](https://github.com/yuxiao-lab/Field/releases/tag/v0.1.0): [mouse models](https://github.com/yuxiao-lab/Field/releases/download/v0.1.0/mouse_model.tar.gz), [encoder](https://github.com/yuxiao-lab/Field/releases/download/v0.1.0/encoder.tar.gz), and [checksums](https://github.com/yuxiao-lab/Field/releases/download/v0.1.0/SHA256SUMS). See the [resource guide](resources/README.md) for extraction and installation instructions.

Download the original public input sections separately. Their required paths and formats are described in the resource guide.

## Documentation

- [Model](docs/model.md): model components and training objectives.
- [Data format](docs/data.md): inputs, manifests, and cached resources.
- [Dependencies](docs/dependencies.md): runtime and optional packages.

## License

[BSD 3-Clause](LICENSE).
