from types import SimpleNamespace
import numpy as np
import torch
from scipy import sparse
from field.training.fast_batch import build_section_metadata, sparse_expression_block, FastBatchPreparer, read_expression
from field.training.reader import LazyArray
from field.training.batch import original_cpu_batch
from field.training.decoder_math import ResidentSplit, run_epoch
from field.models import ResidualWideDecoder


class Reader:
    def __init__(self,data):self.data=data;self.genes=np.arange(len(data['columns']))
    def get(self,section):return self.data
    def fast_metadata(self,section):return build_section_metadata(self.data,len(self.genes))


def fixture():
    random=np.random.default_rng(11)
    raw=random.poisson(.5,(23,17)).astype(np.float64)
    data=dict(counts=sparse.csr_matrix(raw),columns=np.array([2,1,-1,8,0,11,13,9]),
              library_size=raw.sum(1)+.25,embedding=random.normal(size=(23,512)).astype(np.float32))
    reader=Reader(data)
    rows=[dict(section='a',start=0,stop=23,indices=np.arange(23)[::-1])]
    split=ResidentSplit(LazyArray(rows,reader,'embedding'),LazyArray(rows,reader,'expression'),
                        [dict(start=0,stop=23)], [torch.tensor(data['columns']>=0)])
    return data,reader,split


def test_sparse_float_rounding_is_bitwise_identical():
    data,reader,split=fixture()
    for lo,hi in [(0,23),(1,8),(7,23)]:
        actual=read_expression(split.expression,lo,hi)
        expected=split.expression[lo:hi]
        assert np.array_equal(actual.view(np.uint16),expected.view(np.uint16))


def test_threaded_subchunk_preparation_preserves_boundaries_and_values():
    _,_,split=fixture();group=[(8,17,0),(0,8,0),(17,23,0)]
    expected=original_cpu_batch(split,group)
    with FastBatchPreparer(workers=3,pin_memory=False,combine='preallocate',subchunk_rows=3) as preparer:
        actual=preparer.prepare_batch(split,group)
    assert actual[2:]==expected[2:]
    torch.testing.assert_close(actual[0],expected[0],rtol=0,atol=0)
    torch.testing.assert_close(actual[1],expected[1],rtol=0,atol=0)


def test_noncanonical_csr_has_exact_fallback():
    data,reader,split=fixture()
    data['counts']=sparse.csr_matrix((np.array([1.,2.]),np.array([0,0]),np.array([0,2]+[2]*22)),shape=(23,17))
    assert not build_section_metadata(data,8)['eligible']
    np.testing.assert_array_equal(read_expression(split.expression,0,23),split.expression[0:23])


def test_corrected_runtime_consumes_all_prefetched_batches():
    _,_,split=fixture();model=ResidualWideDecoder(512,8,8,16,1)
    with FastBatchPreparer(workers=2,pin_memory=False,combine='preallocate',subchunk_rows=3) as preparer:
        result=run_epoch(model,split,torch.zeros(8,dtype=torch.float16),torch.ones(8,dtype=torch.float16),
                         4,2,(1.,.1,.1,.05),1,42,None,prepare_batch=preparer.prepare_batch)
    assert result[2]==3 and result[3]==23
    assert np.isfinite(result[0]).all()
