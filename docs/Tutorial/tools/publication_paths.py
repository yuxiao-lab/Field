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
    old = "reviews, output / 'icpc/label_decisions.csv', output / 'reviewed',"
    new = "reviews, resource_dir / 'liver/label_decisions.csv', output / 'reviewed',"
    if old in code:
        # Only relocate the exact approved CSV; preserve the original execution record.
        import hashlib
        import json
        from pathlib import Path
        resources = Path(__file__).resolve().parents[3] / 'resources/liver'
        receipt = json.loads((resources / 'label_decisions.manifest.json').read_text())
        digest = hashlib.sha256((resources / 'label_decisions.csv').read_bytes()).hexdigest()
        if digest != receipt['decision_csv_sha256']:
            raise ValueError('Fixed review input differs from its provenance manifest')
        code = code.replace(old, new)
    return code
