"""Explicit display-only substitutions for historical tutorial outputs.

Raw execution records, output values and their checksums remain unchanged.
These substitutions do not represent a new model run.
"""
PATH_ALIASES = {
    'outputs/mouse_E11p5_to_E12p5_20261207_full':
        'outputs/mouse_E11p5_to_E12p5_full',
}


def publication_code(code):
    """Apply exact path substitutions and spacing without changing recorded outputs."""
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
    # Separate resource cleanup from the embedding summary in the published view.
    # Keep the executed snapshot and its checksums unchanged.
    code = code.replace(
        "    print('Embedding:', cache['embedding'].shape)\nsource.file.close()",
        "    print('Embedding:', cache['embedding'].shape)\n\nsource.file.close()",
    )
    # Keep loop bodies separate from the following summary tables.
    code = code.replace(
        "    source.file.close()\nprediction_manifest =",
        "    source.file.close()\n\nprediction_manifest =",
    )
    code = code.replace(
        "                           CNS=scores['cell_number_skill'], Overall=scores['group442_total_score']))\nscore_table =",
        "                           CNS=scores['cell_number_skill'], Overall=scores['group442_total_score']))\n\nscore_table =",
    )
    return code
