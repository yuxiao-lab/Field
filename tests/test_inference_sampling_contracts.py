"""Growth sampling and physical-scale input validation."""

import numpy as np
import pytest

from field.common import sampling


@pytest.mark.parametrize('value', [[], [np.nan], [np.inf], [[0., 1.]], np.array([1j]), ['1'], [True]])
def test_invalid_growth_values_are_rejected_before_sampling(monkeypatch, value):
    monkeypatch.setattr(np.random, 'default_rng', lambda *a: pytest.fail('Invalid inputs must not draw parents'))
    with pytest.raises(ValueError): sampling.population_sample(value, 'p')


@pytest.mark.parametrize('seed', [1.5, True, '42', None])
def test_noninteger_seeds_rejected(seed):
    with pytest.raises(ValueError): sampling.population_sample(np.zeros(4), 'p', seed)


@pytest.mark.parametrize('change', ['negative_parent', 'float_parent', 'outside_parent', 'empty_parent',
                                    'bool_parent', 'center_shape', 'center_nan', 'radius_nan', 'radius_zero',
                                    'radius_bool', 'radius_overflow', 'xy_nan', 'xy_complex', 'zero_cloud'])
def test_invalid_physical_scaling(change):
    xy, parent, radius, center = np.array([[0., 0.], [1., 1.], [2., 0.]]), np.array([0, 2]), 2., np.array([3., 4.])
    if change == 'negative_parent': parent = [-1]
    elif change == 'float_parent': parent = [1.5]
    elif change == 'outside_parent': parent = [3]
    elif change == 'empty_parent': parent = []
    elif change == 'bool_parent': parent = [True]
    elif change == 'center_shape': center = [1.]
    elif change == 'center_nan': center[0] = np.nan
    elif change == 'radius_nan': radius = np.nan
    elif change == 'radius_zero': radius = 0.
    elif change == 'radius_bool': radius = True
    elif change == 'radius_overflow': radius = 1e100
    elif change == 'xy_nan': xy[0, 0] = np.nan
    elif change == 'xy_complex': xy = xy.astype(complex)+1j
    else: xy[:] = 1.
    with pytest.raises(ValueError): sampling.scale_shape(xy, parent, radius, center)


