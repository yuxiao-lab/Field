"""Resolve historical cluster-level groups without changing explicit unit identities."""


def canonical_unit_level(value):
    value = str(value)
    if value in {'whole', 'whole_slice'}:
        return 'whole_slice'
    if value in {'single', 'cluster', 'multi', 'composite'} or (
        value.startswith('grid') and value[4:].isdigit() and int(value[4:]) >= 1
    ):
        return value
    raise ValueError(f'Unknown training unit level: {value!r}')


def is_cluster_level(value):
    return canonical_unit_level(value) != 'whole_slice'


def matches_unit_level(value, requested):
    requested = canonical_unit_level(requested)
    return is_cluster_level(value) if requested == 'cluster' else canonical_unit_level(value) == requested
