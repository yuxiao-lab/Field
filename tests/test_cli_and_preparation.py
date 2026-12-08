import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import anndata as ad
from field.cli import run
from field.inference.preparation import prepare_source


def test_source_preparation_and_qc_cli(tmp_path):
    x=np.ones((6,4),dtype=np.float32);x[5]=0
    a=ad.AnnData(x,obs=pd.DataFrame({'celltype':['Liver']*4+['Other']*2},index=[f'c{i}' for i in range(6)]),var=pd.DataFrame(index=[f'g{i}' for i in range(4)]))
    a.obsm['spatial']=np.array([[0,0],[1,0],[0,1],[1,1],[2,1],[9,9]],float)
    a.write_h5ad(tmp_path/'raw.h5ad')
    cfg=tmp_path/'qc.json';cfg.write_text(json.dumps(dict(source_path='raw.h5ad',output_path='qc.h5ad',min_genes=2,min_cells=2)))
    result=run('qc',cfg)
    assert ad.read_h5ad(result).shape==(5,4)
    prepared=prepare_source(tmp_path/'raw.h5ad',tmp_path/'prepared',min_genes=2,min_cells=2,
        roi=dict(tissue_key='celltype',tissue_label='Liver',margin=0))
    data=ad.read_h5ad(prepared['source_h5ad'])
    assert data.obs_names.tolist()==['c0','c1','c2','c3']
    np.testing.assert_array_equal(data.obsm['spatial'],a.obsm['spatial'][:4])
    assert not data.uns['independent_test_preparation']['other_section_used_for_selection']
    np.testing.assert_array_equal(ad.read_h5ad(tmp_path/'raw.h5ad').X,a.X)


def test_transform_cli_and_unresolved_variable(tmp_path,monkeypatch):
    a=ad.AnnData(np.ones((2,2)),obs=pd.DataFrame(index=['a','b']),var=pd.DataFrame(index=['x','y']))
    a.obsm['spatial']=np.array([[1.,2.],[3.,4.]])
    a.write_h5ad(tmp_path/'raw.h5ad')
    c=tmp_path/'transform.json';c.write_text(json.dumps(dict(source='raw.h5ad',output_path='transformed.h5ad',matrix=[[1,0,2],[0,-1,0],[0,0,1]])))
    p=run('transform',c);result=ad.read_h5ad(p)
    np.testing.assert_array_equal(result.obsm['spatial'],a.obsm['spatial'])
    np.testing.assert_array_equal(result.obsm['spatial_aligned'],[[3,-2],[5,-4]])
    with pytest.raises(FileExistsError):run('transform',c)
    monkeypatch.delenv('SPATIALT_MISSING_FOR_TEST',raising=False)
    c.write_text(json.dumps(dict(source='${SPATIALT_MISSING_FOR_TEST}',output_path='new.h5ad')))
    with pytest.raises(ValueError,match='Unresolved'):run('qc',c)
