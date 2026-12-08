"""Explicit path-only substitutions for displaying historical tutorial outputs.

Raw execution records, output values and their checksums remain unchanged.
These substitutions do not represent a new model run.
"""
PATH_ALIASES = {
    'outputs/mouse_E11p5_to_E12p5_20261207_full':
        'outputs/mouse_E11p5_to_E12p5_full',
}


def publication_code(code):
    """Replace only the exact quoted output-directory literal."""
    for old, new in PATH_ALIASES.items():
        for quote in ("'", '"'):
            code = code.replace(quote + old + quote, quote + new + quote)
    return code
