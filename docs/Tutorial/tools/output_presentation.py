"""Create concise public output views without modifying archived execution records."""
from copy import deepcopy
import hashlib
import json
import re
from output_layout import layout_outputs, layout_audit


def text_value(value):
    return ''.join(value) if isinstance(value, list) else str(value)


def annotation_log_text(text):
    """Refresh annotation wording in display views, keeping archived logs intact."""
    return text.replace('expression and frozen annotations saved',
                        'expression and predicted tissue annotations saved')


def portable_text(text):
    """Replace local account paths with portable display paths."""
    def replace(match):
        path = match.group(0)
        if '/site-packages/' in path:
            return '<environment>/site-packages/' + path.split('/site-packages/', 1)[1]
        if '/Field/docs/Tutorial/' in path:
            return path.split('/Field/docs/Tutorial/', 1)[1]
        if '/Field/' in path:
            return path.split('/Field/', 1)[1]
        return '<local-path>'

    # A delimiter guard excludes slashes inside embedded image base64 payloads.
    return re.sub(r'(?<![A-Za-z0-9+/])/(?:data|home|mnt|Users)/[^\s"\'<>]+',
                  replace, text)


_QUIET_WARNING = re.compile(
    r'IProgress not found|pynvml package is deprecated|zero-centering a sparse array|'
    r'In the future, the default backend for leiden|Use `squidpy\.pl\.spatial_scatter|'
    r'Use anndata.concat instead of AnnData.concatenate|Received a view of an AnnData. Making a copy.|'
    r'consider updating your call to make use of `continuation`|'
    r'To achieve the future defaults please pass:')
_WARNING = re.compile(r'(?:^|: )([A-Za-z]*Warning: .*)')
_CRITICAL = re.compile(r'Traceback|\b(?:[A-Za-z]+Error|ERROR|FATAL)\b')


def _clean_lines(text):
    lines, skip_indented = [], False
    for raw in re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', text).splitlines():
        if _QUIET_WARNING.search(raw):
            skip_indented = True
            continue
        if skip_indented and (not raw.strip() or raw.startswith((' ', '\t'))):
            continue
        skip_indented = False
        warning = _WARNING.search(raw)
        if warning:
            raw = warning.group(1)
            skip_indented = True
        if not raw.strip() or re.fullmatch(r'[=\-]{8,}', raw.strip()):
            continue
        raw = portable_text(raw.rstrip())
        if not lines or raw != lines[-1]:
            lines.append(raw)
    return lines


def _excerpt(lines, indices):
    result, previous = [], -1
    for index in sorted(set(indices)):
        if index > previous + 1:
            result.append('...')
        result.append(lines[index])
        previous = index
    if previous < len(lines) - 1:
        result.append('...')
    return '\n'.join(result) + ('\n' if result else '')


def compact_stream(text):
    """Keep sampled progress and final results, marking omitted log lines explicitly."""
    lines = _clean_lines(annotation_log_text(text))
    if not lines:
        return ''
    if any(_CRITICAL.search(line) for line in lines):
        return '\n'.join(lines) + '\n'
    selected = set()
    warnings = {}
    for index, line in enumerate(lines):
        if _WARNING.search(line):
            warnings.setdefault(line, index)
    selected.update(warnings.values())

    epoch_rows = {}
    for index, line in enumerate(lines):
        match = re.match(r'(FM_EPOCH|DECODER_EPOCH|ENDPOINT_FINETUNING_EPOCH) (\{.*\})$', line)
        if not match:
            continue
        prefix, payload = match.groups()
        values = json.loads(payload)
        keys = ('epoch', 'split', 'train_total', 'val_total', 'total')
        kept = {key: values[key] for key in keys if key in values}
        lines[index] = prefix + ' ' + json.dumps(kept) + ' ...'
        epoch_rows.setdefault((prefix, values.get('split')), []).append(index)
    if epoch_rows:
        for indices in epoch_rows.values():
            selected.update((indices[0], indices[-1]))
        selected.update(i for i, line in enumerate(lines) if line.startswith('Selected '))
        return _excerpt(lines, selected)

    if any(line.startswith('ITERATION ') for line in lines):
        for pattern, first, last in (
            (r'^\[pre-iteration QC\]', 2, 0),
            (r'^\[iter \d+\] SLAT ', 1, 1),
            (r'^ITER\b', 0, 1),
            (r'^Remaining\b', 0, 1),
            (r'^\[final-projection\]', 1, 1),
            (r'^\[cleanup-h5ad\] kept ', 0, 1),
        ):
            indices = [i for i, line in enumerate(lines) if re.search(pattern, line)]
            selected.update(indices[:first])
            if last:
                selected.update(indices[-last:])
        return _excerpt(lines, selected)

    progress = [i for i, line in enumerate(lines)
                if re.match(r'^(?:Loading weights:|\[embedding\]|\[rollout\])', line)]
    if progress:
        # Keep each progress family at its first and last recorded update.
        for prefix in ('Loading weights:', '[embedding]', '[rollout]'):
            indices = [i for i in progress if lines[i].startswith(prefix)]
            if indices:
                selected.update((indices[0], indices[-1]))
        other = [i for i in range(len(lines)) if i not in progress and not _WARNING.search(lines[i])]
        # Preserve printed arrays, tables and evaluation summaries in full.
        selected.update(other)
        return _excerpt(lines, selected)
    if len(lines) > 18:
        selected.update(range(3))
        selected.update(range(len(lines) - 8, len(lines)))
        return _excerpt(lines, selected)
    return '\n'.join(lines) + '\n'


def present_outputs(outputs):
    """Return derived outputs with compact streams and unchanged figures and scores."""
    result, streams = [], []

    def flush():
        if streams:
            text = compact_stream(''.join(text_value(o.get('text', '')) for o in streams))
            if text:
                result.append(dict(output_type='stream', name='stdout', text=text.splitlines(True)))
            streams.clear()

    for original in layout_outputs(outputs):
        if original['output_type'] == 'stream':
            streams.append(original)
            continue
        flush()
        output = deepcopy(original)
        for mime in ('text/plain', 'text/html'):
            if mime in output.get('data', {}):
                value = text_value(output['data'][mime])
                # HTML placeholders must remain visible text, not unknown elements.
                portable = portable_text(value)
                if mime == 'text/html':
                    portable = re.sub(r'<(home|project|environment)>', r'&lt;\1&gt;', portable)
                output['data'][mime] = portable.splitlines(True)
        result.append(output)
    flush()
    return result


def present_notebook(cells):
    """Produce public notebook views while retaining raw-output provenance metadata."""
    cells = deepcopy(cells)
    for cell in cells:
        # Preserve approved figures and scores; refresh only the displayed log wording.
        if cell.get('metadata', {}).get('field_publication_snapshot'):
            for output in cell.get('outputs', []):
                if output.get('output_type') == 'stream':
                    original = text_value(output.get('text', ''))
                    updated = annotation_log_text(original)
                    if updated != original:
                        output['text'] = updated.splitlines(True)
            continue
        outputs = cell.get('outputs')
        if not outputs:
            continue
        original = json.dumps(outputs, sort_keys=True, ensure_ascii=False).encode()
        cell['outputs'] = present_outputs(outputs)
        cell.setdefault('metadata', {})['field_output_presentation'] = {
            'view': 'compact-portable',
            'figure_layout': layout_audit(outputs),
            'original_output_count': len(outputs),
            'original_outputs_sha256': hashlib.sha256(original).hexdigest(),
            'archive': 'See notebook metadata.field_execution for the complete executed notebook.',
        }
    return cells
