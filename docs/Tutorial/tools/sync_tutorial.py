"""Build Python, notebook and offline HTML from one canonical tutorial."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

from figure_presentation import apply_notebook_presentation
from output_presentation import present_notebook
from configuration_provenance import validate_configuration_refresh
from publication_paths import publication_code, PATH_ALIASES
from publication_snapshot import restore_publication


VISUAL_EXAMPLES = {
    'mouse_prediction': 'Mouse_visual_walkthrough.ipynb',
    'liver_transfer_val': 'Liver_transfer_visual_walkthrough.ipynb',
    'human_embryo': 'Human_embryo_visual_walkthrough.ipynb',
}

ADDITIONAL_TUTORIALS = {
    'LIVER_QUICKSTART.md': 'Liver_quickstart.ipynb',
    'HUMAN_EMBRYO_PREPROCESSING.md': 'Human_embryo_preprocessing.ipynb',
    'HUMAN_EMBRYO_ENCODING.md': 'Human_embryo_encoding.ipynb',
    'HUMAN_EMBRYO_TRANSPORT.md': 'Human_embryo_transport.ipynb',
    'HUMAN_EMBRYO_TRAINING.md': 'Human_embryo_training.ipynb',
    'HUMAN_EMBRYO_PREDICTION.md': 'Human_embryo_prediction.ipynb',
    'HUMAN_EMBRYO_EVALUATION.md': 'Human_embryo_evaluation.ipynb',
}

LIVER_STEPS = (
    'inputs', 'roi_qc_icpc', 'review_canonical', 'units_encoding',
    'transport', 'training', 'prediction', 'evaluation',
)
LIVER_PHASES = dict(zip(LIVER_STEPS, ('preprocessing', 'preprocessing', 'review',
                                    'model', 'model', 'model', 'model', 'model')))


def liver_cell_metadata(index, count=8):
    """Identify each liver cell and the kernel phase that executed it."""
    steps = ('inputs', 'preprocessing_imports', 'roi_qc', 'icpc', *LIVER_STEPS[2:]) if count == 10 else LIVER_STEPS
    step = steps[index]
    phase = 'preprocessing' if step in ('preprocessing_imports', 'roi_qc', 'icpc') else LIVER_PHASES[step]
    return dict(field_step=step, field_execution_phase=phase)


def restore_liver_execution(root, cells):
    """Verify the original execution before distributing its ROI/ICPC outputs."""
    from copy import deepcopy
    current = [cell for cell in cells if cell['cell_type'] == 'code']
    if len(current) == 8:
        return _restore_liver_execution_legacy(root, cells)
    if len(current) != 10:
        raise ValueError('Expected eight legacy or ten split Liver cells')
    combined = deepcopy(current[2])
    combined['source'] = (''.join(current[2]['source']).rstrip('\n') + '\n'
                          + ''.join(current[3]['source'])).splitlines(True)
    legacy = [deepcopy(current[0]), combined, *deepcopy(current[4:])]
    # Validate the historical reference against its original fixed review input.
    # The new user-filled CSV cell has not been executed; do not attach old outputs to it.
    review_prefix = "decisions_file = output / 'icpc/review_decisions.csv'\n"
    review_code = ''.join(legacy[2]['source'])
    custom_review = review_code.startswith(review_prefix)
    if custom_review:
        original_review = review_code[len(review_prefix):].replace(
            "reviews, decisions_file, output / 'reviewed',",
            "reviews, resource_dir / 'liver/label_decisions.csv', output / 'reviewed',",
        )
        legacy[2]['source'] = original_review.splitlines(True)
    for index, cell in enumerate(legacy):
        cell['metadata'] = liver_cell_metadata(index, count=8)
    execution = _restore_liver_execution_legacy(root, legacy)
    for source, saved in [(current[0], legacy[0]), *zip(current[4:], legacy[2:])]:
        if source is current[4] and custom_review:
            source['execution_count'] = None
            source['outputs'] = []
            source['metadata']['field_execution_pending'] = 'current review_decisions.csv required'
        else:
            source.update(deepcopy(saved))
    execution['review_input_changed'] = custom_review
    execution['displayed_results_kind'] = 'historical_reference_not_current_review'
    outputs = legacy[1]['outputs']
    # Split at the first verified figure: preceding logs belong to ROI/QC.
    boundary = 0
    if outputs:
        boundary = next((i + 1 for i, item in enumerate(outputs)
                         if item.get('output_type') == 'display_data'
                         and any(k.startswith('image/') for k in item.get('data', {}))), 0)
        if not boundary:
            raise ValueError('The original ROI/ICPC output has no ROI figure')
    for source, selected in [(current[2], outputs[:boundary]), (current[3], outputs[boundary:])]:
        source['execution_count'] = legacy[1]['execution_count']
        source['outputs'] = deepcopy(selected)
        source['metadata']['field_original_execution_step'] = 'roi_qc_icpc'
    current[1]['execution_count'] = None
    current[1]['outputs'] = []
    execution['presentation_layout'] = 'split ROI/QC and ICPC; imports unexecuted'
    return execution


def _restore_liver_execution_legacy(root, cells):
    """Restore verified completed liver cells while leaving unfinished cells empty."""
    root = Path(root).resolve()
    published = restore_publication(root, 'liver_quickstart', cells)
    if published is not None:
        return published
    manifest_path = root / 'examples/liver_quickstart/execution/latest.json'
    if not manifest_path.exists():
        return dict(loaded=False)
    manifest = json.loads(manifest_path.read_text())
    status = manifest.get('status')
    if status not in ('PARTIAL', 'COMPLETE'):
        raise ValueError('Liver execution status must be PARTIAL or COMPLETE')
    relative = Path(manifest['notebook'])
    path = (root / relative).resolve()
    if (relative.is_absolute() or '..' in relative.parts or not path.is_relative_to(root)
            or path == root / 'Liver_quickstart.ipynb' or not path.is_file()):
        raise ValueError('Liver execution notebook must be a separate local file')
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if manifest.get('notebook_sha256') != digest:
        raise ValueError('Liver execution notebook checksum does not match its manifest')
    recorded = [c for c in json.loads(content)['cells'] if c['cell_type'] == 'code']
    current = [c for c in cells if c['cell_type'] == 'code']
    steps = [c.get('metadata', {}).get('field_step') for c in recorded]
    if steps != list(LIVER_STEPS) or len(current) != len(LIVER_STEPS):
        raise ValueError('Liver execution steps differ from the current tutorial')
    completed = manifest.get('completed_steps')
    if not isinstance(completed, list) or completed != list(LIVER_STEPS[:len(completed)]):
        raise ValueError('Completed liver steps must form a continuous tutorial prefix')
    if (status == 'COMPLETE') != (len(completed) == len(LIVER_STEPS)):
        raise ValueError('Liver execution status disagrees with its completed steps')
    code_hashes = {}
    phase_counts = {}
    for source, executed, step in zip(current, recorded, LIVER_STEPS):
        code = ''.join(source['source'])
        if publication_code(''.join(executed['source'])) != code:
            raise ValueError(f'Liver execution code is stale: {step}')
        code_hashes[step] = hashlib.sha256(''.join(executed['source']).encode()).hexdigest()
        phase = LIVER_PHASES[step]
        recorded_phase = executed.get('metadata', {}).get('field_execution_phase', phase)
        if recorded_phase != phase:
            raise ValueError(f'Liver execution phase differs from the tutorial: {step}')
        count, outputs = executed.get('execution_count'), executed.get('outputs')
        if not isinstance(outputs, list) or any(
                not isinstance(output, dict) or output.get('output_type') not in
                ('stream', 'display_data', 'execute_result') for output in outputs):
            raise ValueError(f'Liver execution has an error or invalid output: {step}')
        if step in completed:
            if type(count) is not int or count <= phase_counts.get(phase, 0):
                raise ValueError(f'Liver execution count is invalid within its kernel phase: {step}')
            if any(output.get('execution_count') != count for output in outputs
                   if output['output_type'] == 'execute_result'):
                raise ValueError(f'Liver result count differs from its executed cell: {step}')
            phase_counts[phase] = count
        elif count is not None or outputs:
            raise ValueError(f'Unfinished liver cell must have no execution output: {step}')
    if manifest.get('code_sha256') != code_hashes:
        raise ValueError('Liver execution code checksums do not match the current tutorial')
    for index, (source, executed) in enumerate(zip(current, recorded)):
        source['metadata'].update(liver_cell_metadata(index, count=8))
        source['execution_count'] = executed['execution_count']
        source['outputs'] = executed['outputs']
        if 'field_display_refresh' in executed.get('metadata', {}):
            source['metadata']['field_display_refresh'] = executed['metadata']['field_display_refresh']
    for source, presented in zip(current, apply_notebook_presentation(current)):
        source.clear()
        source.update(presented)
    return dict(loaded=True, status=status, manifest=str(manifest_path.relative_to(root)),
                notebook=str(relative), notebook_sha256=digest, code_sha256=code_hashes,
                completed_steps=completed, code_cells=len(current),
                completed_code_cells=len(completed),
                output_cells=sum(bool(c['outputs']) for c in current))


def notebook_markdown(text):
    """Omit marked figure and log previews supplied by notebook execution outputs."""
    text = re.sub(
        r'<!-- notebook: runtime-figure -->\s*\n!\[[^\]]*\]\([^\n]+\)\s*\n?',
        '', text,
    )
    return re.sub(
        r'<!-- notebook: runtime-output -->\s*\n```text\n.*?\n```[ \t]*\n?',
        '', text, flags=re.S,
    ).strip()


def notebook_payload(cells, prefix='field'):
    """Create an unexecuted notebook with stable cell identifiers."""
    for index, cell in enumerate(cells):
        cell['id'] = f'{prefix}-{index + 1:03d}'
    return dict(cells=cells, nbformat=4, nbformat_minor=5,
                metadata=dict(kernelspec=dict(display_name='Python (Field)',
                                              language='python', name='python3'),
                              language_info=dict(name='python')))


def restore_main_execution(root, cells):
    """Restore completed mouse outputs only when every executed code cell still matches."""
    published = restore_publication(root, 'mouse_prediction', cells)
    if published is not None:
        return published
    manifest_path = root / 'examples/mouse_prediction/execution/latest.json'
    if not manifest_path.exists():
        return dict(loaded=False)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('status') != 'COMPLETE':
        raise ValueError('Mouse execution manifest must describe a completed run')
    relative = Path(manifest['notebook'])
    path = (root / relative).resolve()
    if (relative.is_absolute() or '..' in relative.parts or not path.is_relative_to(root.resolve())
            or path == (root / 'Field_tutorial.ipynb').resolve() or not path.is_file()):
        raise ValueError('Mouse execution notebook must be a separate local file')
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if manifest.get('notebook_sha256') != digest:
        raise ValueError('Mouse execution notebook checksum does not match its manifest')
    recorded = [c for c in json.loads(content)['cells'] if c['cell_type'] == 'code']
    current = [c for c in cells if c['cell_type'] == 'code']
    expected_steps = [c['metadata']['field_step'] for c in current]
    actual_steps = [c.get('metadata', {}).get('field_step') for c in recorded]
    if actual_steps != expected_steps or len(set(actual_steps)) != len(actual_steps):
        raise ValueError('Mouse execution steps differ from the current tutorial')
    refresh = validate_configuration_refresh(root, manifest, recorded)
    phase_counts = {}
    for source, executed in zip(current, recorded):
        step = source['metadata']['field_step']
        code = re.sub(r'^# Field tutorial step: [a-z][a-z0-9_]*\n', '', ''.join(executed['source']))
        if publication_code(code) != ''.join(source['source']):
            raise ValueError(f'Mouse execution code is stale: {step}')
        count, outputs = executed.get('execution_count'), executed.get('outputs')
        phase = executed.get('metadata', {}).get('field_execution_phase', 'main')
        if phase != 'main' and (refresh is None or step != 'configure_prediction' or phase != refresh['execution_phase']):
            raise ValueError('Unexpected mouse execution session')
        if type(count) is not int or count <= phase_counts.get(phase, 0) or not isinstance(outputs, list):
            raise ValueError(f'Mouse execution is incomplete or out of order: {step}')
        if any(output.get('output_type') not in ('stream', 'display_data', 'execute_result')
               for output in outputs):
            raise ValueError(f'Mouse execution has an error or invalid output: {step}')
        phase_counts[phase] = count
    for source, executed in zip(current, recorded):
        if 'field_execution_phase' in executed.get('metadata', {}):
            source['metadata']['field_execution_phase'] = executed['metadata']['field_execution_phase']
        source['execution_count'] = executed['execution_count']
        source['outputs'] = executed['outputs']
        if 'field_display_refresh' in executed.get('metadata', {}):
            source['metadata']['field_display_refresh'] = executed['metadata']['field_display_refresh']
    for source, presented in zip(current, apply_notebook_presentation(current)):
        source.clear()
        source.update(presented)
    return dict(loaded=True, manifest=str(manifest_path.relative_to(root)),
                notebook=str(relative), notebook_sha256=digest,
                code_cells=len(current), output_cells=sum(bool(c['outputs']) for c in current),
                configuration_refresh=refresh, publication_path_aliases=PATH_ALIASES)


def mouse_visual_notebook(manifest):
    """Build a linear replay notebook using the completed mouse tutorial outputs."""
    def markdown(text):
        return dict(cell_type='markdown', metadata={}, source=text.splitlines(True))

    def code(text, step):
        ast.parse(text)
        return dict(cell_type='code', metadata={'field_visual_step': step},
                    source=text.splitlines(True), execution_count=None, outputs=[])

    base = 'examples/mouse_prediction'
    cells = [markdown(
        f"# {manifest['title']}\n\n"
        'Run from `docs/Tutorial` after completing the mouse tutorial to regenerate the figures.\n'),
        code(
            'from pathlib import Path\n'
            'from examples.mouse_prediction.replay_current import MouseReplay\n'
            'from examples.mouse_prediction.tutorial_plots import display_figure\n\n'
            "run_dir = Path('outputs/mouse_E11p5_to_E12p5_20261207_full').resolve()\n"
            "resource_dir = Path('../../resources').resolve()\n"
            "output_dir = Path('visual_outputs/mouse_E11p5_to_E12p5_20261207_full')\n"
            "replay = MouseReplay(run_dir, resource_dir, Path('configs/tutorial_mouse.json'))\n"
            "print('Data:', run_dir)\n"
            "print('Figures:', output_dir.resolve())\n", 'setup')]
    for step in manifest['steps']:
        cells.append(markdown(
            f"## {step['title']}\n\n"
            f"[SVG]({base}/{step['svg']})\n"))
        cells.append(code(
            f"paths = replay.plot_step({step['id']!r}, output_dir)\n"
            "display_figure(paths['png'])\n"
            "print('SVG:', paths['svg'])\n", step['id']))
    return notebook_payload(cells, prefix='mouse-prediction')


def visual_notebook(example, manifest):
    """Build linear plotting cells from a saved-results example manifest."""
    if example == 'mouse_prediction':
        return mouse_visual_notebook(manifest)

    def markdown(text):
        return dict(cell_type='markdown', metadata={}, source=text.splitlines(True))

    def code(text, step):
        ast.parse(text)
        return dict(cell_type='code', metadata={'field_visual_step': step},
                    source=text.splitlines(True), execution_count=None, outputs=[])

    options = ''.join(f', {key}={value!r}' for key, value in manifest.get('plot_kwargs', {}).items())
    base = f'examples/{example}'
    cells = [markdown(
        f"# {manifest['title']}\n\n"
        'Run from `docs/Tutorial` to regenerate figures from the supplied data. Figures are saved to `visual_outputs`.\n'),
        code(
            'from pathlib import Path\n'
            'import importlib.util\n'
            'import os\n'
            'import sys\n'
            'from IPython.display import Image, display\n\n'
            f"example_dir = Path('{base}')\n"
            f"spec = importlib.util.spec_from_file_location('field_{example}_figures', "
            "example_dir / 'plot_steps.py')\n"
            'visuals = importlib.util.module_from_spec(spec)\n'
            'sys.modules[spec.name] = visuals\n'
            'spec.loader.exec_module(visuals)\n'
            "output_root = Path(os.environ.get('FIELD_VISUAL_OUTPUT', 'visual_outputs'))\n"
            f"output_dir = output_root / '{example}'\n"
            'output_dir.mkdir(parents=True, exist_ok=True)\n'
            "print('Figures:', output_dir.resolve())\n", 'setup')]
    for step in manifest['steps']:
        cells.append(markdown(
            f"## {step['title']}\n\n{step['caption']}\n\n"
                        f"[SVG]({base}/{step['svg']})\n"))
        cells.append(code(
            f"paths = visuals.plot_step({step['id']!r}, output_dir{options})\n"
            "display(Image(filename=str(paths['png'])))\n"
            "print('SVG:', paths['svg'])\n", step['id']))
    return notebook_payload(cells, prefix=example.replace('_', '-'))


def sync_visual_notebooks(root):
    """Generate one visual replay notebook for each documented example."""
    examples = []
    for example, filename in VISUAL_EXAMPLES.items():
        folder = root / 'examples' / example
        manifest = json.loads((folder / 'steps.json').read_text())
        if not manifest['steps'] or len({s['id'] for s in manifest['steps']}) != len(manifest['steps']):
            raise ValueError(f'Empty or repeated visual steps: {example}')
        for step in manifest['steps']:
            for key in ('png', 'svg'):
                path = Path(step[key])
                if path.is_absolute() or '..' in path.parts or not (folder / path).is_file():
                    raise ValueError(f'Invalid figure path: {example}/{path}')
        notebook = visual_notebook(example, manifest)
        (root / filename).write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + '\n')
        examples.append(dict(example=example, notebook=filename,
                             plot_steps=len(manifest['steps']), execution_outputs=False))
    return examples


def sync_additional_notebooks(root):
    """Build additional linear tutorials from their Markdown code blocks."""
    generated = []
    for source, filename in ADDITIONAL_TUTORIALS.items():
        text = (root / source).read_text()
        cells, cursor = [], 0
        for match in re.finditer(r'```python\n(.*?)\n```', text, re.S):
            prose = text[cursor:match.start()].strip()
            if prose:
                cells.append(dict(cell_type='markdown', metadata={}, source=notebook_markdown(prose).splitlines(True)))
            code = match.group(1)
            ast.parse(code)
            cells.append(dict(cell_type='code', metadata={}, source=code.splitlines(True),
                              execution_count=None, outputs=[]))
            cursor = match.end()
        prose = text[cursor:].strip()
        if prose:
            cells.append(dict(cell_type='markdown', metadata={}, source=notebook_markdown(prose).splitlines(True)))
        liver = source == 'LIVER_QUICKSTART.md'
        execution = dict(loaded=False)
        if liver:
            code_cells = [cell for cell in cells if cell['cell_type'] == 'code']
            if len(code_cells) not in (8, 10):
                raise ValueError('Unexpected Liver code-cell layout')
            for index, cell in enumerate(code_cells):
                cell['metadata'].update(liver_cell_metadata(index, count=len(code_cells)))
            execution = restore_liver_execution(root, cells)
        notebook = notebook_payload(present_notebook(cells), prefix='liver-quickstart' if liver else 'human-embryo')
        if execution['loaded']:
            notebook['metadata']['field_execution'] = execution
        (root / filename).write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + '\n')
        entry = dict(source=source, notebook=filename,
                     code_cells=sum(cell['cell_type'] == 'code' for cell in cells))
        if liver:
            entry['execution'] = execution
        generated.append(entry)
    return generated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--report', type=Path, help='Optional JSON validation report.')
    args = parser.parse_args()
    root = args.root.resolve()
    text = (root/'TUTORIAL.md').read_text()
    cells, cursor = [], 0
    for match in re.finditer(r'```python\n(.*?)\n```', text, re.S):
        prose = text[cursor:match.start()].strip()
        if prose:
            cells.append(dict(cell_type='markdown', metadata={}, source=notebook_markdown(prose).splitlines(True)))
        source = match.group(1)
        ast.parse(source)
        metadata = {}
        step = re.fullmatch(r'# Field tutorial step: ([a-z][a-z0-9_]*)', source.partition('\n')[0])
        if step:
            metadata['field_step'] = step.group(1)
            if step.group(1) == 'encode':
                metadata['tags'] = ['requires-pretrained-encoder']
            elif step.group(1) in {'evaluate', 'plot_scores'}:
                metadata['tags'] = ['requires-observed-reference']
        if step:
            source = source.partition('\n')[2]
        cells.append(dict(cell_type='code', metadata=metadata, source=source.splitlines(True),
                          execution_count=None, outputs=[]))
        cursor = match.end()
    prose = text[cursor:].strip()
    if prose:
        cells.append(dict(cell_type='markdown', metadata={}, source=notebook_markdown(prose).splitlines(True)))
    execution = restore_main_execution(root, cells)
    notebook = notebook_payload(present_notebook(cells))
    if execution['loaded']:
        notebook['metadata']['field_execution'] = execution
    (root/'Field_tutorial.ipynb').write_text(json.dumps(notebook, ensure_ascii=False, indent=2)+'\n')
    script = ['# Generated from TUTORIAL.md; edit that source and rerun tools/sync_tutorial.py.\n']
    for cell in cells:
        if cell['cell_type'] == 'markdown':
            script.append('\n# %% [markdown]\n')
            script.extend('# '+line.rstrip('\n')+'\n' for line in cell['source'])
        else:
            script.append('\n# %%\n'+''.join(cell['source'])+'\n')
    script = ''.join(script)
    ast.parse(script)
    (root/'Field_tutorial.py').write_text(script)
    visual_report = sync_visual_notebooks(root)
    additional_report = sync_additional_notebooks(root)
    from render_html import build_html
    html_report = build_html(root)
    report = dict(source='TUTORIAL.md', source_sha256=hashlib.sha256(text.encode()).hexdigest(),
                  python_cells=sum(c['cell_type']=='code' for c in cells), notebook_cells=len(cells),
                  all_code_cells_parse=True,
                  saved_notebook_has_no_execution_outputs=not any(c.get('outputs') for c in cells),
                  main_execution=execution,
                  visual_examples=visual_report, html=html_report)
    report['additional_tutorials'] = additional_report
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
