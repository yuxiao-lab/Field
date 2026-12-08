"""Local U-FGW and sparse whole-unit unbalanced transport implementations."""
from .dispatch import (TransportConfig, UnitTransport, compute_unit_transport,
                       transport_protocol, unit_seed, save_transport_cache,
                       load_transport_cache)

__all__ = ['TransportConfig', 'UnitTransport', 'compute_unit_transport',
           'transport_protocol', 'unit_seed', 'save_transport_cache', 'load_transport_cache',
           'ScalableUFGWPairBuilder', 'PairBuilderResult', 'solve_sparse_whole_slice_uot']


def __getattr__(name):
    """Load solver dependencies only when their public entry points are requested."""
    if name in ('ScalableUFGWPairBuilder', 'PairBuilderResult'):
        from . import pair_builders
        return getattr(pair_builders, name)
    if name == 'solve_sparse_whole_slice_uot':
        from .sparse_uot import solve_sparse_whole_slice_uot
        return solve_sparse_whole_slice_uot
    raise AttributeError(name)
