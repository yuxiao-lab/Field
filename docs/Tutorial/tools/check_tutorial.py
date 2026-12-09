"""Check generated tutorial synchronization, local links and real API signatures."""
import argparse
import ast
import importlib
import inspect
import json
from pathlib import Path
import re
from output_presentation import present_notebook


def check_visual_notebooks(root):
    """Check replay cells, source summaries and bundled figure paths."""
    from sync_tutorial import VISUAL_EXAMPLES, visual_notebook

    checked = []
    for example, filename in VISUAL_EXAMPLES.items():
        folder = root / 'examples' / example
        manifest = json.loads((folder / 'steps.json').read_text())
        notebook = json.loads((root / filename).read_text())
        assert notebook == visual_notebook(example, manifest), filename
        current_mouse = example == 'mouse_prediction'
        if current_mouse:
            assert (folder / 'replay_current.py').is_file(), example
            assert 'source_data' not in json.dumps(notebook), example
            assert 'replay_current' in json.dumps(notebook), example
        else:
            assert (folder / 'plot_steps.py').is_file(), example
            assert any((folder / 'source_data').glob('*')), example
        cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
        for cell in cells:
            tree = ast.parse(''.join(cell['source']))
            assert not any(isinstance(n, (ast.If, ast.IfExp)) for n in ast.walk(tree))
            assert cell['execution_count'] is None and cell['outputs'] == []
        assert len(cells) == len(manifest['steps']) + 1
        for step in manifest['steps']:
            for key in ('png', 'svg'):
                path = Path(step[key])
                assert not path.is_absolute() and '..' not in path.parts
                assert (folder / path).is_file(), (example, path)
        checked.append(dict(example=example, plot_steps=len(manifest['steps']),
                            figures=len(manifest['steps']) * 2,
                            source_summaries_present=not current_mouse,
                            current_run_data=current_mouse,
                            linear_code=True, execution_outputs=False))
    return checked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--report', type=Path, help='Optional JSON validation report.')
    args = parser.parse_args()
    root = args.root.resolve()
    prose = (root/'TUTORIAL.md').read_text()
    blocks = [re.sub(r'^# Field tutorial step: [a-z][a-z0-9_]*\n', '', block)
              for block in re.findall(r'```python\n(.*?)\n```', prose, re.S)]
    notebook = json.loads((root/'Field_tutorial.ipynb').read_text())
    actual = [''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code']
    assert actual == blocks
    assert 'FIELD_TUTORIAL_STEPS' not in prose
    conditional_nodes = [node for code in blocks for node in ast.walk(ast.parse(code))
                         if isinstance(node, (ast.If, ast.IfExp))]
    assert not conditional_nodes, 'Reader-facing tutorial must execute linearly.'
    code_cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    for cell in code_cells:
        step = cell['metadata']['field_step']
        expected = {'encode': ['requires-pretrained-encoder'],
                    'evaluate': ['requires-observed-reference'],
                    'plot_scores': ['requires-observed-reference']}.get(step, [])
        assert cell['metadata'].get('tags', []) == expected
    from sync_tutorial import restore_main_execution
    clean_cells = json.loads(json.dumps(code_cells))
    for cell in clean_cells:
        cell['execution_count'], cell['outputs'] = None, []
    execution = restore_main_execution(root, clean_cells)
    clean_cells = present_notebook(clean_cells)
    for actual_cell, expected_cell in zip(code_cells, clean_cells):
        assert actual_cell['execution_count'] == expected_cell['execution_count']
        assert actual_cell['outputs'] == expected_cell['outputs']
    if execution['loaded']:
        assert notebook['metadata'].get('field_execution') == execution
    else:
        assert 'field_execution' not in notebook['metadata']
    notebook_prose = '\n'.join(''.join(c['source']) for c in notebook['cells']
                               if c['cell_type'] == 'markdown')
    from sync_tutorial import notebook_markdown
    image_links = re.findall(r'!\[[^\]]*\]\(([^)]+)\)', notebook_markdown(prose))
    assert image_links == re.findall(r'!\[[^\]]*\]\(([^)]+)\)', notebook_prose)
    ast.parse((root/'Field_tutorial.py').read_text())
    imported = []
    for document in root.rglob('*.md'):
        for code in re.findall(r'```python\n(.*?)\n```', document.read_text(), re.S):
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('field'):
                    module = importlib.import_module(node.module)
                    for alias in node.names:
                        assert hasattr(module, alias.name), (document.name, node.module, alias.name)
                        imported.append(node.module+'.'+alias.name)
    missing = []
    for document in root.rglob('*.md'):
        for target in re.findall(r'\]\(([^)]+)\)', document.read_text()):
            if target.startswith(('http:', 'https:', '#')):
                continue
            target = target.split('#', 1)[0]
            if not (document.parent / target).exists():
                missing.append((document.name, target))
    assert not missing, missing
    from field import PredictionConfig
    from field.encoder import embed_source
    from field.inference.preparation import prepare_source
    for path in sorted((root/'configs').glob('tutorial_*.json')):
        cfg = json.loads(path.read_text())
        if 'qc' in cfg:
            inspect.signature(prepare_source).bind(
                'raw.h5ad', 'prepared', **cfg['qc'], roi=cfg.get('roi'),
            )
            assert cfg['qc'] == dict(min_genes=60, min_cells=60)
        if 'encoder' in cfg:
            encoder = {'model_dir': 'resources/nicheformer', **cfg['encoder']}
            inspect.signature(embed_source).bind('prepared.h5ad', 'encoded.npz', **encoder)
        if 'prediction' in cfg:
            prediction = dict(
                source_h5ad='prepared.h5ad', source_cache='encoded.npz',
                flow_checkpoint='flow.pt', decoder_checkpoint='decoder.pt',
                normalization='normalization.npz', output_path='forecast.h5ad',
                pair_id='source__target', conditioning_t1=0.0, conditioning_t2=1.0,
                source_stage_id=0, target_stage_id=1, scale_ratio=1.0,
                scale_provenance='training-only model resource',
            )
            prediction.update(cfg['prediction'])
            inspect.signature(PredictionConfig).bind(**prediction)
            assert 'target_h5ad' not in cfg['prediction']
            assert cfg['prediction']['steps'] == 200
    visual_examples = check_visual_notebooks(root)
    from sync_tutorial import ADDITIONAL_TUTORIALS, liver_cell_metadata, restore_liver_execution
    additional = []
    for source, filename in ADDITIONAL_TUTORIALS.items():
        expected = re.findall(r'```python\n(.*?)\n```', (root / source).read_text(), re.S)
        additional_notebook = json.loads((root / filename).read_text())
        cells = additional_notebook['cells']
        actual = [''.join(c['source']) for c in cells if c['cell_type'] == 'code']
        assert actual == expected, filename
        additional_execution = dict(loaded=False)
        if source == 'LIVER_QUICKSTART.md':
            current = [dict(cell_type='code', metadata=liver_cell_metadata(index, count=len(expected)),
                            source=code.splitlines(True), execution_count=None, outputs=[])
                       for index, code in enumerate(expected)]
            additional_execution = restore_liver_execution(root, current)
            current = present_notebook(current)
            recorded = [c for c in cells if c['cell_type'] == 'code']
            for saved, verified in zip(recorded, current):
                assert saved['metadata'] == verified['metadata'], filename
                assert saved['execution_count'] == verified['execution_count'], filename
                assert saved['outputs'] == verified['outputs'], filename
            if additional_execution['loaded']:
                assert additional_notebook['metadata'].get('field_execution') == additional_execution
            else:
                assert 'field_execution' not in additional_notebook['metadata']
        else:
            assert all(not c.get('outputs', []) for c in cells)
            assert all(c['execution_count'] is None for c in cells if c['cell_type'] == 'code')
        for code in actual:
            assert not any(isinstance(n, (ast.If, ast.IfExp)) for n in ast.walk(ast.parse(code)))
        entry = dict(source=source, notebook=filename, code_cells=len(actual))
        if source == 'LIVER_QUICKSTART.md':
            entry['execution'] = additional_execution
        additional.append(entry)
    report = dict(status='PASS', canonical_source='TUTORIAL.md', synchronized_python_cells=len(blocks),
                  notebook_cells=len(notebook['cells']), unique_field_imports=sorted(set(imported)),
                  local_document_links_valid=True, mouse_and_human_signatures_valid=True,
                  tutorial_if_nodes=0, linear_execution=True, resource_tags_valid=True,
                  defaults_combined_with_explicit_paths=True,
                  embedded_main_tutorial_figures=len(image_links),
                  main_execution=execution,
                  visual_examples=visual_examples)
    report['additional_tutorials'] = additional
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
