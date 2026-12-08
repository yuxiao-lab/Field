"""Frozen Nicheformer with explicit mouse/human mapping and normalization."""
from importlib import import_module
_EXPORTS = {
    'embed_source': 'nicheformer', 'validate_source_embedding': 'validation',
    'gene_mapping': 'mapping', 'align_human_counts': 'preparation',
    'fit_technology_mean': 'preparation', 'validate_technology_mean': 'preparation',
}
__all__ = list(_EXPORTS)

def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(f'.{_EXPORTS[name]}', __name__), name)
    globals()[name] = value
    return value
