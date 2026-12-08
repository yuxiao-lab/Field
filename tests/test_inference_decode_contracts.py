import numpy as np
import pytest
import torch

from field.inference.decode import decode_batches


class IdentityDecoder(torch.nn.Module):
    def forward(self, value):
        return value, value


def arguments():
    return dict(decoder=IdentityDecoder().eval(), standardized_q=np.arange(24, dtype=np.float32).reshape(6, 4) / 11,
                parent=np.array([5, 0, 5, 2]), q_mean=np.arange(4, dtype=np.float32) / 5,
                q_std=np.full(4, .3, np.float32), gene_mean=np.arange(4, dtype=np.float32) / 7,
                gene_std=np.full(4, .8, np.float32), batch_size=3)


def test_decode_keeps_original_inverse_transforms_and_repeated_parent_order():
    args = arguments()
    actual = list(decode_batches(**args))
    raw = args['standardized_q'][args['parent']] * args['q_std'] + args['q_mean']
    expected = np.maximum(raw * args['gene_std'] + args['gene_mean'], 0).astype(np.float32)
    assert [(lo, hi) for lo, hi, _ in actual] == [(0, 3), (3, 4)]
    np.testing.assert_array_equal(np.concatenate([value for _, _, value in actual]).view(np.uint32), expected.view(np.uint32))
    args['parent'] = np.array([], np.int64)
    assert list(decode_batches(**args)) == []


@pytest.mark.parametrize('parent', [np.array([1.2]), np.array([True]), np.array([[-1]]), np.array([-1]), np.array([6])])
def test_parent_indices_reject_coercion_and_out_of_range_access(parent):
    args = arguments(); args['parent'] = parent
    with pytest.raises((ValueError, IndexError)):
        list(decode_batches(**args))


@pytest.mark.parametrize('name,value', [('batch_size', 1.5), ('batch_size', True), ('batch_size', 0),
    ('q_mean', np.zeros((1, 4))), ('q_std', np.zeros(4)), ('q_std', np.full(4, np.inf)),
    ('gene_mean', np.full(4, np.nan)), ('gene_std', np.ones(3)), ('gene_std', -np.ones(4)),
    ('gene_mean', np.ones(4, dtype=np.complex64)), ('gene_std', np.ones(4, dtype=np.complex64)),
    ('standardized_q', np.ones(4))])
def test_decode_shape_statistics_and_batch_contracts(name, value):
    args = arguments(); args[name] = value
    with pytest.raises(ValueError):
        list(decode_batches(**args))


@pytest.mark.parametrize('case', ['row_broadcast', 'negative_inf', 'nan_state'])
def test_invalid_decoder_rows_or_nonfinite_values_cannot_be_hidden_by_clamping(case):
    args = arguments()
    class BadDecoder(torch.nn.Module):
        def forward(self, value):
            return (value[:1] if case == 'row_broadcast' else torch.full_like(value, -float('inf'))), value
    if case == 'nan_state': args['standardized_q'][5, 0] = np.nan
    else: args['decoder'] = BadDecoder()
    with pytest.raises(ValueError):
        list(decode_batches(**args))
