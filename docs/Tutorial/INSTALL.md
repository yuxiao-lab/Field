# Installation

```bash
cd Field
```

## 1. Create the model environment

```bash
conda create -n field python=3.11 pip -y
conda activate field
```

## 2. Install PyTorch and Field

The GPU installation below uses the CUDA 12.6 build. For other hardware, see the [PyTorch installation options](https://pytorch.org/get-started/locally/). Your NVIDIA driver must support the selected build.

### 2.1. Install PyTorch

```bash
python -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cu126
```

For CPU-only use, change the index to `https://download.pytorch.org/whl/cpu` and set `device='cpu', precision='float32'` for encoding.

### 2.2. Install Field

```bash
python -m pip install --index-url https://pypi.org/simple -c requirements/field-runtime-py311.txt '.[embedding,docs,test]' ipykernel jupyterlab
```

## 3. Open a notebook

```bash
python -m ipykernel install --user --name field --display-name 'Python (Field)'
jupyter lab docs/Tutorial
```

Select the `Python (Field)` kernel in your notebook.

## 4. Create the ICPC environment

Create a separate environment for ICPC.

```bash
python3.11 -m venv .venv-field-icpc
source .venv-field-icpc/bin/activate
python -m pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -c requirements/field-icpc-py311.txt '.[preprocessing,test]' scSLAT==0.3.0 torch-geometric==2.5.3
python -m pip install torch-scatter==2.1.2 torch-sparse==0.6.18 torch-cluster==1.6.3 --only-binary=:all: --find-links https://data.pyg.org/whl/torch-2.3.0+cu121.html
python -m pip install ipykernel
python -m ipykernel install --user --name field-icpc --display-name 'Python (Field ICPC)'
```

Use the `Python (Field ICPC)` kernel for ICPC and `Python (Field)` for encoding and training. For other installation options, see [scSLAT](https://slat.readthedocs.io/en/latest/install.html) and [PyG](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

## 5. Prepare models and data

Download `mouse_model.tar.gz`, `encoder.tar.gz` and `SHA256SUMS` from the model release described in the [resource instructions](../../resources/README.md). Place them in the parent directory of the Field checkout. From that directory, run:

```bash
sha256sum -c SHA256SUMS
mkdir -p bundles
tar -xzf mouse_model.tar.gz -C bundles
tar -xzf encoder.tar.gz -C bundles
cd Field
python tools/install_tutorial_resources.py --bundle-root ../bundles --profile all
```

Download public input sections separately into `resources/data/mouse/` or `resources/data/human_embryo/`, using the filenames listed in the resource instructions. The Human modules generate their intermediates from these sections and the supplied input tables; clusters that do not match the recorded review decisions require new review. Default parameters are in `docs/Tutorial/configs/`. Run tutorial notebooks from `docs/Tutorial`, so `../../resources` resolves to this checkout's resource directory. See [dependencies and external resources](../dependencies.md) and [data requirements](../data.md) for the required formats.

## 6. Dependency versions

| Component | Model environment | ICPC environment |
|---|---|---|
| PyTorch | 2.12.0+cu126 | 2.3.1+cu121 |
| NumPy | 1.26.4 | 1.26.4 |
| SciPy | 1.16.3 | 1.16.3 |
| pandas | 2.3.3 | 1.5.3 |
| AnnData | 0.11.4 | 0.11.4 |
| Workflow dependencies | Transformers 5.15.1 | scSLAT 0.3.0, PyG 2.5.3 |
