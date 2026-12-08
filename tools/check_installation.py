"""Check a non-editable Field installation and its optional workflow backends."""
from pathlib import Path
import argparse
import importlib
import importlib.metadata as metadata
import json
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embedding', action='store_true')
    parser.add_argument('--preprocessing', action='store_true')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    import numpy as np
    import anndata as ad
    import torch
    from scipy import sparse
    import field
    import matplotlib
    matplotlib.use('Agg')
    from field.data_preprocessing import filter_source
    from field.visualization import plot_spatial_comparison
    from field import PredictionConfig, predict
    from field.training import train_fm, train_decoder, train_endpoint_finetuning
    from field.transport import TransportConfig
    from field.evaluation import evaluate_prediction
    package = Path(field.__file__).resolve()
    if not package.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError('Field must be installed in the active environment, not imported from a checkout')
    with tempfile.TemporaryDirectory(prefix='field-install-check-') as directory:
        root = Path(directory)
        source = ad.AnnData(np.array([[1,0,0],[0,2,0],[1,1,3],[0,0,0]], dtype=np.float32))
        source.obsm['spatial'] = np.array([[0,0],[1,0],[0,1],[1,1]], dtype=np.float32)
        source.write_h5ad(root/'raw.h5ad')
        prepared = filter_source(root/'raw.h5ad', root/'qc.h5ad', min_genes=1, min_cells=1)
        result = ad.read_h5ad(prepared)
        assert result.shape == (3,3)
        assert np.array_equal(result.obsm['spatial'], source.obsm['spatial'][:3])
        plot_spatial_comparison({'QC':result}, root/'qc.svg')
        assert (root/'qc.svg').is_file()
        for format_name in ('csr', 'csc'):
            matrix = getattr(sparse, f'{format_name}_matrix')(source.X)
            path = root / f'{format_name}.h5ad'
            ad.AnnData(matrix).write_h5ad(path)
            backed = ad.read_h5ad(path, backed='r')
            try:
                assert np.array_equal(backed.X[:2, :2].toarray(), source.X[:2, :2])
            finally:
                backed.file.close()
    value = torch.arange(4, dtype=torch.float32, device=args.device)
    assert float((value*value).sum().cpu()) == 14
    packages = ['fields','numpy','scipy','pandas','torch','anndata','h5py','scikit-learn','matplotlib','POT']
    checks = {'installed_package_location':True,'public_api_imports':True,'h5ad_qc':True,'backed_sparse_csr_csc':True,'coordinates_preserved':True,'svg_export':True,'tensor_device':args.device}
    if args.embedding:
        for module in ['transformers','accelerate','safetensors','numba']:importlib.import_module(module)
        from transformers import AutoModelForMaskedLM
        from field.encoder import embed_source,validate_source_embedding
        packages += ['transformers','accelerate','safetensors','numba']
        checks['embedding_dependencies'] = True
    if args.preprocessing:
        for module in ['scanpy','bbknn','igraph','leidenalg','skmisc','scSLAT']:importlib.import_module(module)
        from field.data_preprocessing.icpc import _load_backend
        assert _load_backend().run_SLAT is not None
        packages += ['scanpy','bbknn','igraph','leidenalg','scikit-misc','scSLAT','torch-geometric']
        checks['icpc_backend_import'] = True
    cli = subprocess.run([str(Path(sys.executable).parent/'field'),'--version'],text=True,capture_output=True,check=True)
    report = dict(status='PASS',python=sys.version.split()[0],prefix=sys.prefix,field_path=str(package),cli=cli.stdout.strip(),checks=checks,versions={name:metadata.version(name) for name in packages},gpu_available=torch.cuda.is_available(),external_model_inference_executed=False)
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
