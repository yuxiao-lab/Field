"""Wrapper defaults, provenance, failures and backend identity."""
from pathlib import Path
from dataclasses import dataclass
import json
from types import SimpleNamespace
import pytest
from field.data_preprocessing import run_icpc
import field.data_preprocessing.icpc as wrapper


@pytest.fixture
def backend(monkeypatch):
    @dataclass
    class Config:
        co_key: str=''
        resolutions: tuple=()
        min_genes_qc: int=0
        min_cells_qc: int=0
        quality_cutoff: float=0
        distance_quantile: float=0
        step1_match_stop_ratio: float=0
        min_remaining_cells_stop: int=0
        max_iter: object=None
        save_plots: bool=True
        save_intermediate: bool=False
    calls=[]
    def run(sample_files, out_root, *, write_final_h5ad=True, **kwargs):
        calls.append((sample_files,out_root,write_final_h5ad,kwargs))
        if write_final_h5ad:
            final=Path(out_root)/'final'; final.mkdir()
            for name in sample_files:
                (final/f'{name}.final_with_iterative_annotation.h5ad').write_bytes(b'final test fixture')
        return {'stop_reason':'remaining_cells_below_threshold'}
    b=SimpleNamespace(__file__=__file__,run_pipeline_with_step1_stop=run,IterativeSLATConfig=Config,_validate_sample_cache_names=lambda names:None)
    monkeypatch.setattr(wrapper,'_load_backend',lambda:b)
    return b,calls


def inputs(tmp_path):
    a,b=tmp_path/'a.h5ad',tmp_path/'b.h5ad';a.write_bytes(b'a');b.write_bytes(b'b')
    return {'a':a,'b':b}


def test_forward_current_defaults_and_no_overwrite(tmp_path,backend):
    files=inputs(tmp_path);out=tmp_path/'result';r=run_icpc(files,out)
    call=backend[1][0];kw=call[3]
    assert kw['resolutions']==(.2,) and kw['co_key']=='co_leiden_r0_2'
    assert kw['min_remaining_cells_stop']==200 and kw['max_iter'] is None
    assert kw['min_genes_qc']==kw['min_cells_qc']==60
    assert kw['quality_cutoff']==.01 and kw['distance_quantile']==.99
    assert r['stop_reason']=='remaining_cells_below_threshold'
    record=json.loads((out/'ICPC_RUN.json').read_text());assert record['status']=='complete'
    assert not record['coordinates_transformed']
    assert files['a'].read_bytes()==b'a'
    with pytest.raises(FileExistsError):run_icpc(files,out)


def test_resolution_override_and_failed_run_record(tmp_path,backend):
    files=inputs(tmp_path);out=tmp_path/'result'
    run_icpc(files,out,resolution=.8,min_remaining_cells_stop=None)
    assert backend[1][0][3]['resolutions']==(.8,)
    assert backend[1][0][3]['min_remaining_cells_stop'] is None
    def fail(*args,**kwargs):raise RuntimeError('simulated backend failure')
    backend[0].run_pipeline_with_step1_stop=fail
    with pytest.raises(RuntimeError):run_icpc(files,tmp_path/'failed')
    assert json.loads((tmp_path/'failed/ICPC_RUN.json').read_text())['status']=='failed'


def test_unknown_configuration_rejected_before_output(tmp_path,backend):
    with pytest.raises(TypeError):run_icpc(inputs(tmp_path),tmp_path/'result',unknown_field=1)
    assert not (tmp_path/'result').exists()
