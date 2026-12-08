"""Synthetic vocabulary resources and an offline frozen-encoder stub."""
import gzip
import json
import numpy as np
import pandas as pd
import h5py
import pytest
from scipy import sparse


@pytest.fixture
def resources(tmp_path):
    model = tmp_path / 'model'
    model.mkdir()
    genes = [f'ENSG{i:011d}' for i in range(20310)]
    vocab = {g: i+30 for i, g in enumerate(genes)}
    (model / 'vocab.json').write_text(json.dumps(vocab))
    (model / 'config.json').write_text('{}')
    with h5py.File(model / 'model.h5ad', 'w') as h:
        var = h.create_group('var')
        var.attrs['_index'] = '_index'
        var.create_dataset('_index', data=np.asarray(genes, dtype=object), dtype=h5py.string_dtype())
    gtf = tmp_path / 'genes.gtf.gz'
    with gzip.open(gtf, 'wt') as f:
        for i, symbol in [(0, 'A'), (1, 'B'), (2, 'Ambiguous'), (3, 'Ambiguous')]:
            f.write(f'1\tsource\tgene\t1\t2\t.\t+\t.\tgene_id "{genes[i]}.1"; gene_name "{symbol}";\n')
    hgnc = tmp_path / 'resources' / 'hgnc_complete_set.txt'
    hgnc.parent.mkdir()
    pd.DataFrame([
        dict(ensembl_gene_id=genes[0], status='Approved', symbol='A', alias_symbol='AliasA', prev_symbol='OldA'),
        dict(ensembl_gene_id=genes[1], status='Approved', symbol='B', alias_symbol='Shared', prev_symbol=''),
        dict(ensembl_gene_id=genes[2], status='Approved', symbol='C', alias_symbol='Shared', prev_symbol=''),
    ]).to_csv(hgnc, sep='\t', index=False)
    ortholog = tmp_path / 'ortholog.tsv'
    pd.DataFrame([
        ['a', genes[0], 'ortholog_one2one', '1'],
        ['a_alias', genes[0], 'ortholog_one2many', '1'],
        ['b', genes[1], 'ortholog_one2many', '1'],
        ['b', genes[2], 'ortholog_one2one', '1'],
        ['bad', genes[3], 'ortholog_one2one', '0'],
    ], columns=['Gene name', 'Human gene stable ID', 'Human homology type', 'Human orthology confidence [0 low, 1 high]']).to_csv(ortholog, sep='\t', index=False)
    return dict(model=model, genes=genes, vocab=vocab, gtf=gtf, hgnc=hgnc, ortholog=ortholog)


def test_shared_frozen_encoder_mouse_and_human(resources, tmp_path, monkeypatch):
    import torch
    import transformers
    import anndata as ad
    from field.encoder import embed_source
    r = resources
    created = []
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.calls = []
        def get_embeddings(self, input_ids, attention_mask, layer, with_context):
            assert not torch.is_grad_enabled()
            assert not self.training and not self.weight.requires_grad
            assert layer == -1 and with_context is False
            self.calls.append(input_ids.cpu().clone())
            return input_ids.sum(1).float()[:, None].expand(-1, 512)
    def factory(*args, **kwargs):
        assert kwargs == {'trust_remote_code': True, 'local_files_only': True}
        model = Model()
        created.append(model)
        return model
    monkeypatch.setattr(transformers.AutoModelForMaskedLM, 'from_pretrained', factory)
    for species, names in [('mouse', ['a', 'b']), ('human', ['A', 'B'])]:
        a = ad.AnnData(sparse.csr_matrix([[2, 1], [1, 3]], dtype=np.float32))
        a.obs_names = ['second', 'first']
        a.var_names = names
        a.layers['count'] = a.X.copy()
        a.obsm['spatial'] = np.array([[9., 2.], [1., 4.]])
        kwargs = dict(ortholog_table=r['ortholog']) if species == 'mouse' else dict(
            gtf_path=r['gtf'], hgnc_path=r['hgnc'], technology_mean=np.ones(20310),
            technology_mean_metadata={'fit_split': 'train', 'fit_sample_ids': ['training_slice'], 'frozen': True},
            min_encoder_gene_cells=1)
        output = tmp_path / f'{species}.npz'
        embed_source(a, output, model_dir=r['model'], species=species, batch_size=1, device='cpu', precision='float32', **kwargs)
        with np.load(output, allow_pickle=False) as cache:
            assert cache['embedding'].shape == (2, 512)
            assert cache['cell_id'].tolist() == ['second', 'first']
            np.testing.assert_array_equal(cache['spatial'], a.obsm['spatial'])
        meta = json.loads(output.with_suffix('.metadata.json').read_text())
        assert meta['frozen_model'] and not meta['target_T2_used']
        assert meta['context_tokens'] == ([6, 0, 4] if species == 'mouse' else [5, 0, 4])
        assert created[-1].calls[0][0, :3].tolist() == meta['context_tokens']
        with pytest.raises(FileExistsError):
            embed_source(a, output, model_dir=r['model'], species=species, device='cpu', precision='float32', **kwargs)
